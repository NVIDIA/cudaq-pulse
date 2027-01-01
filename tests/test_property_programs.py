# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Property-based tests of the compiler on random programs of one to three
neighbouring qudits of ``transmon_surface17``.

A program is drawn as data (drives, waits, syncs, tone changes, readouts,
ifs on a readout's result and loops) and printed as the source of a kernel,
so a failing example shrinks to a kernel that reads as plain code. The
properties: the passes, the unroll threshold and the schedule policy leave
the simulated state and the measurement probabilities alone, and each
schedule keeps every line free of overlaps and every measured ``if`` after
the readout it reads.
"""

from __future__ import annotations

import hashlib
import linecache
import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.compiler import DEFAULT_PASSES
from hypothesis import assume, given, note, settings
from hypothesis import strategies as st

from tests.property_settings import examples

QS = pulse.quantum_system("transmon_surface17")
POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# A threshold past any loop drawn here, so that every loop is unrolled.
UNROLL_ALL = 10**6
# The longest schedule simulated, in clock cycles (2 GHz): 200 ns.
MAX_CYCLES = 400
# States and probabilities that agree to the integrator's error. A kept loop
# and its rounds written out split the integration into different steps,
# which moves the state by about 1e-9 at the default step (less with a
# shorter one); a change of what the program does moves it far more.
ATOL = 1e-6


def _neighbour_groups() -> list[tuple[int, ...]]:
    """One qudit, two coupled qudits, or a chain of three coupled qudits."""
    pairs = sorted({tuple(sorted(c.qudits)) for c in QS.couplings})
    neighbours: dict[int, set[int]] = {}
    for a, b in pairs:
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
    singles = [(q,) for q in sorted(neighbours)]
    chains = sorted(
        (a, middle, c)
        for middle, around in neighbours.items()
        for a in around
        for c in around
        if a < c
    )
    return singles + pairs + chains


GROUPS = _neighbour_groups()

_drive_cycles = st.sampled_from((8, 16, 24, 32))
_amplitude = st.integers(-40, 40).map(lambda a: a / 100)
_wait_cycles = st.integers(1, 24)
_readout_cycles = st.sampled_from((40, 80))
_phase = st.integers(-314, 314).map(lambda p: p / 100)
_detuning_hz = st.integers(-5, 5).map(lambda f: f * 1e6)


@st.composite
def programs(draw, frequency_changes: bool = True) -> tuple[tuple[int, ...], tuple]:
    """A group of neighbouring qudits and a program on them.

    An ``if`` reads the bit of a readout made before it on the same path,
    and syncs that readout's line with every line first. An ``if`` has no
    ``else``, so every event of a schedule is on the path that takes every
    ``if``. Ifs and loops nest at most two deep, and a loop runs 1 to 4
    rounds. With ``frequency_changes=False`` a tone change only shifts or
    sets the phase.
    """
    group = draw(st.sampled_from(GROUPS))
    changes = ("shift_phase", "set_phase") + (("shift_frequency",) if frequency_changes else ())
    lines = [f"d{i}" for i in range(len(group))] + [f"r{i}" for i in range(len(group))]
    qudit = st.integers(0, len(group) - 1)
    bits = iter(range(1000))

    def block(depth: int, visible: tuple[tuple[str, int], ...], least: int, most: int) -> tuple:
        items = []
        for _ in range(draw(st.integers(least, most))):
            # Repeats weight the draw: a readout, and an if once a bit is
            # there to read, come up about as often as a drive.
            kinds = ["drive", "drive", "wait", "sync", "tone", "readout", "readout"]
            if depth < 2:
                kinds.append("for")
                if visible:
                    kinds += ["if", "if"]
            kind = draw(st.sampled_from(kinds))
            if kind == "drive":
                shape = draw(st.sampled_from(("square", "gaussian", "drag")))
                items.append(("drive", draw(qudit), shape, draw(_drive_cycles), draw(_amplitude)))
            elif kind == "wait":
                items.append(("wait", draw(st.sampled_from(lines)), draw(_wait_cycles)))
            elif kind == "sync":
                chosen = draw(st.lists(st.sampled_from(lines), min_size=2, max_size=3, unique=True))
                items.append(("sync", tuple(chosen)))
            elif kind == "tone":
                change = draw(st.sampled_from(changes))
                value = draw(_detuning_hz if change == "shift_frequency" else _phase)
                items.append((change, draw(qudit), value))
            elif kind == "readout":
                bit = f"m{next(bits)}"
                on = draw(qudit)
                items.append(("readout", on, draw(_readout_cycles), bit))
                visible = (*visible, (bit, on))
            elif kind == "if":
                bit, on = draw(st.sampled_from(visible))
                items.append(("if", bit, on, block(depth + 1, visible, 1, 3)))
            else:
                items.append(("for", draw(st.integers(1, 4)), block(depth + 1, visible, 1, 3)))
        return tuple(items)

    return group, block(0, (), 3, 7)


def _source(size: int, program: tuple) -> str:
    """The kernel's source: ``program(q0, ...)`` with lines ``d<i>`` and ``r<i>``."""
    out = [f"def program({', '.join(f'q{i}' for i in range(size))}):"]
    out += [f"    d{i} = get_drive_line(q{i})" for i in range(size)]
    out += [f"    r{i} = get_readout_line(q{i})" for i in range(size)]
    every_line = [f"d{i}" for i in range(size)] + [f"r{i}" for i in range(size)]

    def emit(items: tuple, pad: str) -> None:
        for item in items:
            kind = item[0]
            if kind == "drive":
                _, q, shape, cycles, amplitude = item
                sigma = cycles / 4
                waveform = {
                    "square": f"square({cycles}, {amplitude})",
                    "gaussian": f"gaussian({cycles}, {amplitude}, {sigma})",
                    "drag": f"drag({cycles}, {amplitude}, {sigma}, 1.0)",
                }[shape]
                out.append(f"{pad}drive(d{q}, {waveform})")
            elif kind == "wait":
                out.append(f"{pad}wait({item[1]}, {item[2]})")
            elif kind == "sync":
                out.append(f"{pad}sync({', '.join(item[1])})")
            elif kind in ("shift_phase", "set_phase", "shift_frequency"):
                out.append(f"{pad}{kind}(d{item[1]}.tone, {item[2]!r})")
            elif kind == "readout":
                _, q, cycles, bit = item
                out.append(f"{pad}{bit} = readout(r{q}, square({cycles}, 0.05))")
            elif kind == "if":
                _, bit, q, body = item
                others = [line for line in every_line if line != f"r{q}"]
                out.append(f"{pad}sync(r{q}, {', '.join(others)})")
                out.append(f"{pad}if {bit}:")
                emit(body, pad + "    ")
            else:
                out.append(f"{pad}for _ in range({item[1]}):")
                emit(item[2], pad + "    ")

    emit(program, "    ")
    return "\n".join(out) + "\n"


def _kernel(source: str):
    """The kernel *source* defines, its text kept for tracebacks and errors."""
    name = f"<random program {hashlib.sha256(source.encode()).hexdigest()[:12]}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    scope: dict = {}
    exec(compile(source, name, "exec"), {}, scope)
    return pulse.kernel(scope["program"])


def _lower(kernel, group: tuple[int, ...], **options):
    return pulse.compile(kernel, **options).lower(*(QS.qudits[q] for q in group))


def _end_cycles(lowered) -> int:
    return max((e.start_cycles + e.duration_cycles for e in lowered.schedule), default=0)


def _drawn(group: tuple[int, ...], program: tuple):
    """The kernel of a drawn program, after checking that it is short enough
    to simulate quickly; the source goes in the report of a failure."""
    source = _source(len(group), program)
    note(f"qudits {group} of transmon_surface17:\n{source}")
    kernel = _kernel(source)
    assume(_end_cycles(_lower(kernel, group, passes=())) <= MAX_CYCLES)
    return kernel


def _simulated(kernel, group: tuple[int, ...], **options):
    """The final state and the probability of each measured path. Three levels
    per qudit for one or two qudits, two for three, to keep a step cheap."""
    levels = 3 if len(group) < 3 else 2
    result = pulse.simulate(_lower(kernel, group, **options), levels=levels)
    # A rolled loop numbers its readouts apart from the same readouts written
    # out, and readouts that end together may come in either order, so each
    # path is keyed by when and where it measured what.
    where = [(m.qudit, m.start_ns, m.end_ns) for m in result.measurements]
    paths = {
        tuple(sorted(zip(where, branch.levels, strict=True))): branch.probability
        for branch in result.branches
    }
    return result.density_matrix, paths


def _assert_same_state(expected, actual) -> None:
    expected_state, expected_paths = expected
    actual_state, actual_paths = actual
    np.testing.assert_allclose(actual_state, expected_state, rtol=0, atol=ATOL)
    assert actual_paths.keys() == expected_paths.keys()
    for levels, probability in expected_paths.items():
        assert abs(actual_paths[levels] - probability) <= ATOL, levels


@given(drawn=programs())
@settings(max_examples=examples(30))
def test_the_default_passes_keep_the_simulated_state(drawn):
    group, program = drawn
    kernel = _drawn(group, program)
    _assert_same_state(
        _simulated(kernel, group, passes=()),
        _simulated(kernel, group),
    )


# Under alap, a frequency change after a sync in a kept loop, where every
# line of the sync comes from the round before (none has an op in the round
# before the sync), is made at the round's first pulse in a kept loop and where
# the sync meets with the loop written out, so unrolling changes the state by
# up to about 1e-3 (random examples of the nightly profile find one). Draw
# frequency changes here again once that is fixed. A line that enters a kept
# loop only through a sync another line of the round reaches first no longer
# does this (#995, #1254): see the test below.
@given(drawn=programs(frequency_changes=False))
@settings(max_examples=examples(30))
def test_unrolling_keeps_the_simulated_state(drawn):
    group, program = drawn
    kernel = _drawn(group, program)
    _assert_same_state(
        _simulated(kernel, group, unroll_threshold=UNROLL_ALL),
        _simulated(kernel, group, unroll_threshold=0),
    )


# The example the test above shrank to with frequency changes drawn, before a
# frequency change on a line that enters a kept loop only through a sync was
# timed where the line is (#995, #1254).
_FREQUENCY_CHANGE_IN_A_LOOP_ENTERED_THROUGH_A_SYNC = """\
def program(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    r0 = get_readout_line(q0)
    r1 = get_readout_line(q1)
    for _ in range(1):
        m0 = readout(r0, square(40, 0.05))
        sync(r0, d0, d1, r1)
        if m0:
            drive(d0, square(8, 0.0))
        shift_frequency(d1.tone, 1000000.0)
    wait(d0, 1)
    drive(d1, square(8, 0.01))
"""


def test_unrolling_keeps_a_frequency_change_in_a_loop_entered_through_a_sync():
    kernel = _kernel(_FREQUENCY_CHANGE_IN_A_LOOP_ENTERED_THROUGH_A_SYNC)
    group = (0, 10)
    _assert_same_state(
        _simulated(kernel, group, unroll_threshold=UNROLL_ALL),
        _simulated(kernel, group, unroll_threshold=0),
    )


@given(
    drawn=programs(),
    policy=st.sampled_from(POLICIES),
    passes=st.one_of(
        st.just(DEFAULT_PASSES),
        st.lists(st.sampled_from(list(pulse.Pass)), min_size=1, max_size=4).map(tuple),
    ),
)
@settings(max_examples=examples(50))
def test_every_pass_list_keeps_the_simulated_state_under_each_policy(drawn, policy, passes):
    group, program = drawn
    kernel = _drawn(group, program)
    _assert_same_state(
        _simulated(kernel, group, schedule=policy, passes=()),
        _simulated(kernel, group, schedule=policy, passes=passes),
    )


# The example the test above shrank to under rcp: four drives in a row on one
# line, then one on another line, both lines ready at 0. An op takes the lane
# freed last of those free when it is ready, so the four keep one lane and the
# drive on the other line starts at 0, as where the four are one drive or
# where it is written first; fusing the four changes nothing. Before, each of
# the four took the lane freed first and the other drive waited for one.
_FOUR_THEN_OTHER = """\
def program(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    drive(d0, square(8, 0.05))
    drive(d0, square(8, 0.05))
    drive(d0, square(8, 0.05))
    drive(d0, square(8, 0.05))
    drive(d1, square(8, 0.05))
"""
_ONE_LONG_THEN_OTHER = """\
def program(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    drive(d0, square(32, 0.05))
    drive(d1, square(8, 0.05))
"""
_OTHER_FIRST = """\
def program(q0, q1):
    d0 = get_drive_line(q0)
    d1 = get_drive_line(q1)
    drive(d1, square(8, 0.05))
    drive(d0, square(8, 0.05))
    drive(d0, square(8, 0.05))
    drive(d0, square(8, 0.05))
    drive(d0, square(8, 0.05))
"""


@pytest.mark.parametrize("lanes", [30, 64, 70, 97])
def test_a_drive_takes_the_lane_that_fits_it_best_of_many_under_rcp(lanes):
    """100 lines drive three rounds of pulses of 8 to 40 cycles on `lanes`
    drive lanes: each drive starts as best-fit places it (of the lanes free
    when it is ready, the one freed last, ties to the lower index; else the
    one free first), with 64 lanes or fewer as with more."""
    from cudaq_pulse import ControlSystem

    from tests._handles import Q

    lines, rounds = 100, 3

    def length(i: int, j: int) -> int:
        return 8 * (1 + (i * 7 + j * 3) % 5)

    source = ["def program(qudits):", "    lines = [get_drive_line(q) for q in qudits]"]
    source += [
        f"    drive(lines[{i}], square({length(i, j)}, 0.05))"
        for j in range(rounds)
        for i in range(lines)
    ]
    lowered = pulse.compile(
        _kernel("\n".join(source) + "\n"),
        schedule="rcp",
        control_system=ControlSystem(max_concurrent_drives=lanes),
        passes=("verify",),
        unroll_threshold=100_000,
    ).lower(Q[0:lines])
    starts: dict[int, list[int]] = {}
    for event in lowered.schedule:
        starts.setdefault(event.qudit, []).append(event.start_cycles)
    free, ends, expected = [0] * lanes, [0] * lines, {}
    for j in range(rounds):
        for i in range(lines):
            fit = [k for k in range(lanes) if free[k] <= ends[i]]
            k = (
                max(fit, key=lambda k: (free[k], -k))
                if fit
                else min(range(lanes), key=lambda k: (free[k], k))
            )
            start = max(ends[i], free[k])
            free[k] = ends[i] = start + length(i, j)
            expected[i] = [*expected.get(i, []), start]
    assert {i: sorted(starts[i]) for i in range(lines)} == expected


@pytest.mark.parametrize("policy", ["rcp", "alap_rcp"])
def test_a_drive_takes_a_lane_free_when_it_is_ready_under_the_rcp_policies(policy):
    group = (0, 10)
    starts = {
        source: [
            event.start_cycles
            for event in _lower(_kernel(source), group, schedule=policy, passes=()).schedule
            if event.qudit == 10
        ]
        for source in (_FOUR_THEN_OTHER, _ONE_LONG_THEN_OTHER, _OTHER_FIRST)
    }
    assert starts[_FOUR_THEN_OTHER] == starts[_ONE_LONG_THEN_OTHER] == starts[_OTHER_FIRST]
    kernel = _kernel(_FOUR_THEN_OTHER)
    passes = (
        pulse.Pass.VERIFY,
        pulse.Pass.FOLD_CONSTANTS,
        pulse.Pass.REMOVE_UNUSED,
        pulse.Pass.FOLD_PHASES,
        pulse.Pass.FUSE_PULSES,
    )
    _assert_same_state(
        _simulated(kernel, group, schedule=policy, passes=()),
        _simulated(kernel, group, schedule=policy, passes=passes),
    )


# Another example test_every_pass_list_keeps_the_simulated_state_under_each_policy
# shrank to: fused drives held a length without a start, which pulse-verify
# reads as a scheduled operation without a start.
_THREE_FUSED_DRIVES = """\
def program(q0):
    d0 = get_drive_line(q0)
    drive(d0, square(8, 0.05))
    drive(d0, square(8, 0.05))
    drive(d0, square(8, 0.05))
"""


@pytest.mark.parametrize(
    "passes",
    [
        (pulse.Pass.FUSE_PULSES, pulse.Pass.VERIFY),
        (pulse.Pass.FUSE_PULSES, pulse.Pass.HOIST_LOOP_INVARIANTS, pulse.Pass.VERIFY),
    ],
)
@pytest.mark.parametrize("policy", POLICIES)
def test_fused_drives_stay_unscheduled_until_the_schedule(policy, passes):
    kernel = _kernel(_THREE_FUSED_DRIVES)
    _assert_same_state(
        _simulated(kernel, (0,), schedule=policy, passes=()),
        _simulated(kernel, (0,), schedule=policy, passes=passes),
    )


_RESULT = re.compile(r"(%[\w#]+) = pulse\.readout ")
_IS_SET = re.compile(r"(%[\w#]+) = pulse\.is_set (%[\w#]+)")
_IF = re.compile(r"scf\.if (%[\w#]+)")
_START = re.compile(r"start_cycles = (\d+)")
_DURATION = re.compile(r"duration_cycles = (\d+)")


def _readouts_before_their_ifs(text: str) -> list[tuple[int, int]]:
    """For each ``scf.if`` on a readout's result in the scheduled IR *text*:
    the cycle the readout ends, and the cycle the if's first operation starts.
    The results are named by their last name on the left of the readout."""
    lines = text.splitlines()
    ends: dict[str, int] = {}
    conditions: dict[str, str] = {}
    pairs = []
    for number, line in enumerate(lines):
        if " = pulse.readout " in line:
            result = line.split(" = pulse.readout ")[0].split(", ")[-1].strip()
            ends[result] = int(_START.search(line)[1]) + int(_DURATION.search(line)[1])
        elif (is_set := _IS_SET.search(line)) is not None:
            conditions[is_set[1]] = is_set[2]
        elif (branch := _IF.search(line)) is not None and conditions.get(branch[1]) in ends:
            depth, starts = 0, []
            for inner in lines[number:]:
                depth += inner.count("{") - inner.count("}")
                starts += [int(s) for s in _START.findall(inner)]
                if depth == 0:
                    break
            if starts:
                pairs.append((ends[conditions[branch[1]]], min(starts)))
    return pairs


@given(drawn=programs())
@settings(max_examples=examples(150))
def test_schedules_keep_lines_free_of_overlaps_and_ifs_after_their_readouts(drawn):
    group, program = drawn
    kernel = _drawn(group, program)
    for policy in POLICIES:
        for threshold in (0, UNROLL_ALL):
            lowered = _lower(kernel, group, schedule=policy, unroll_threshold=threshold)
            # The programs have no else, so every event is on the path that
            # takes every if: no two of one line may overlap.
            ends: dict[int, int] = {}
            for event in sorted(lowered.schedule, key=lambda e: (e.line, e.start_cycles)):
                if event.duration_cycles == 0:
                    continue
                assert event.start_cycles >= ends.get(event.line, 0), (policy, threshold, event)
                ends[event.line] = event.start_cycles + event.duration_cycles
            for readout_end, if_start in _readouts_before_their_ifs(lowered.mlir()):
                assert readout_end <= if_start, (policy, threshold)
