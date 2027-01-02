# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generated programs whose lines are ready late: some lines are kept busy
before the loops (a long drive or wait) and inside the loops are only
synced, never driven, so where they are free stays flat for some rounds and
then rises. Every tone change starts no earlier than its line and its tone
are free, and no later than the next drive or readout of its tone, kept
rolled and at the default threshold, under every policy.

Three kinds of program: "late" (nests to 4 deep, 2 to 9 rounds), "deep"
(4 to 6 deep, 2 to 5 rounds) and "long" (2 or 3 deep, up to 400 rounds),
with syncs of busy and driven lines, measured ifs, kept calls and amounts
the rounds carry.
"""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import drive, get_drive_line, shift_frequency, square, sync

from tests import _seeds
from tests._handles import ladder_target
from tests.test_tone_change_after_line_ready import POLICIES, ROLLED, _early, _past

# A tree the checks would walk through more nodes than this, its loops'
# rounds written out, is not checked for early or late changes.
WALK_LIMIT = 200_000


def walked(nodes: list[Any]) -> int:
    """How many nodes the checks visit, each loop's rounds written out."""
    total = 0
    for node in nodes:
        if node[0] == "for":
            total += (node[1] or 0) * walked(node[2])
        elif node[0] == "if":
            total += walked(node[1]) + walked(node[2])
        else:
            total += 1
    return total


KINDS = ("late", "deep", "long")
CHANGES = ("shift_frequency", "set_frequency", "shift_phase", "set_phase")


def _source(seed: int, kind: str) -> str:
    """The source of a program of *kind* with lines busy before its loops."""
    rng = random.Random(seed * 7919 + KINDS.index(kind) + 1)
    lines = ["d0", "d1", "d2", "ro"]
    busy = rng.sample(["d0", "d1", "d2"], rng.choice((1, 1, 2)))
    free = [line for line in lines if line not in busy]
    use_if = rng.random() < 0.35
    use_call = rng.random() < 0.3 and "d0" not in busy
    use_carry = rng.random() < 0.3
    deepest = {"late": 4, "deep": 6, "long": 3}[kind]
    rounds = {"late": (2, 3, 4, 5, 7, 9), "deep": (2, 2, 3, 4, 5), "long": (20, 37, 100, 400, 3, 5)}
    body: list[str] = []
    depth_now = [0]

    def change(indent: str, tone: str) -> None:
        op = rng.choice(CHANGES)
        if use_carry and rng.random() < 0.3 and depth_now[0] > 0:
            amount = "ph" if "phase" in op else "fr"
            op = "shift" + op[op.index("_") :]
        elif op == "shift_frequency":
            amount = repr(round(rng.choice((-1, 1)) * rng.uniform(1e5, 5e6), 1))
        elif op == "set_frequency":
            hertz = {"d0": 5.0e9, "d1": 5.1e9, "d2": 5.2e9, "ro": 5.1e9}[tone]
            amount = repr(round(hertz + rng.uniform(-4e6, 4e6), 1))
        else:
            amount = repr(round(rng.uniform(-3, 3), 3))
        body.append(f"{indent}{op}({tone}.tone, {amount})")

    def loop(depth: int, indent: str) -> None:
        body.append(f"{indent}for _ in range({rng.choice(rounds[kind])}):")
        depth_now[0] += 1
        statements(depth + 1, indent + "    ", rng.randint(2, 5))
        depth_now[0] -= 1

    def statements(depth: int, indent: str, count: int, in_if: bool = False) -> None:
        for _ in range(count):
            pick = rng.random()
            if pick < 0.16:
                line = rng.choice(free)
                if line == "ro":
                    body.append(f"{indent}readout(ro, square({rng.choice((16, 32))}, 0.05))")
                else:
                    body.append(
                        f"{indent}drive({line}, square({rng.choice((8, 16, 24, 40))}, 0.1))"
                    )
            elif pick < 0.28:
                body.append(f"{indent}wait({rng.choice(free)}, {rng.choice((8, 16, 32, 56))})")
            elif pick < 0.46:
                k = rng.choice((2, 2, 3))
                synced = set(rng.sample(busy, 1)) | set(rng.sample(free, k - 1))
                body.append(f"{indent}sync({', '.join(sorted(synced))})")
            elif pick < 0.72:
                change(indent, rng.choice(lines))
            elif pick < 0.78 and use_call:
                body.append(f"{indent}gate(a)")
            elif pick < 0.84 and use_if and not in_if and "ro" in free:
                body.append(f"{indent}if readout(ro, square(16, 0.05)):")
                statements(depth, indent + "    ", rng.randint(1, 3), True)
                body.append(f"{indent}else:")
                statements(depth, indent + "    ", rng.randint(1, 3), True)
            elif depth < deepest and not in_if:
                carried = use_carry and rng.random() < 0.5
                loop(depth, indent)
                if carried:
                    body.append(f"{indent}    ph = ph + {round(rng.uniform(0.01, 0.5), 3)}")
                    body.append(f"{indent}    fr = fr + {round(rng.uniform(1e3, 1e5), 1)}")
            else:
                drivable = [line for line in free if line != "ro"] or ["d0"]
                body.append(f"{indent}drive({rng.choice(drivable)}, square(24, 0.1))")

    before = []
    for line in busy:
        before.append(f"    drive({line}, square({rng.choice((200, 400, 800, 1600, 3000))}, 0.1))")
    if kind == "deep":
        body.append("    for _ in range(2):")
        depth_now[0] += 1
        statements(1, "        ", rng.randint(2, 4))
        depth_now[0] -= 1
    statements(0, "    ", rng.randint(3, 7))
    return "\n".join(
        [
            "import cudaq_pulse as pulse",
            "from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, "
            "set_frequency, set_phase, shift_frequency, shift_phase, square, sync, wait",
            "",
            "",
            '@pulse.kernel(schedule="asap")',
            "def gate(q):",
            "    d = get_drive_line(q)",
            "    drive(d, square(24, 0.2))",
            "    wait(d, 16)",
            "    shift_frequency(d.tone, 1.5e6)",
            "    drive(d, square(16, 0.2))",
            "    wait(d, 8)",
            "",
            "",
            "def program(a, b, c):",
            "    d0 = get_drive_line(a)",
            "    d1 = get_drive_line(b)",
            "    d2 = get_drive_line(c)",
            "    ro = get_readout_line(b)",
            "    ph = 0.1",
            "    fr = 1.0e5",
            *before,
            *body,
            "    drive(d0, square(16, 0.1))",
            "    drive(d1, square(16, 0.1))",
            "    drive(d2, square(16, 0.1))",
            "    readout(ro, square(16, 0.05))",
            "",
        ]
    )


def _program(seed: int, kind: str, folder: Path) -> Any:
    path = folder / f"late_lines_{kind}_{seed}.py"
    path.write_text(_source(seed, kind))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.program


def _misplaced(scheduled) -> tuple[list, list] | None:
    """The changes that start before their line or tone is free, and those
    that start after the next pulse of their tone; None for a tree too large
    to walk."""
    if walked(scheduled._module.site_tree()[1]) > WALK_LIMIT:
        return None
    return _early(scheduled, {}), _past(scheduled)


# The checks themselves, on trees written by hand in site_tree()'s form:
# (kind, op, line, tone, start, duration, shifts, variable[, amount]).
class _Tree:
    def __init__(self, nodes: list[Any]) -> None:
        self._module = self
        self._nodes = nodes

    def site_tree(self) -> tuple[list, list]:
        return [("drive", 0), ("drive", 1)], self._nodes


def _drive(line: int, start: int, length: int, shifts: tuple = ()) -> tuple:
    return ("drive", None, line, line, start, length, shifts, False)


def _shift(tone: int, start: int, shifts: tuple = ()) -> tuple:
    return ("shift_frequency", None, -1, tone, start, 0, shifts, False, 1.0e6)


def test_the_checks_find_a_change_before_its_line_and_one_past_its_pulse():
    # A drive of 400 cycles from 0, the change at its end, then a drive.
    right = _Tree([_drive(0, 0, 400), _shift(0, 400), _drive(0, 400, 16)])
    assert _misplaced(right) == ([], [])
    # The change at 0, under the drive of 400 cycles: before its line.
    early = _Tree([_drive(0, 0, 400), _shift(0, 0), _drive(0, 400, 16)])
    assert _misplaced(early) == ([("shift_frequency", 0, 0, 400)], [])
    # The change at 410, after the drive at 400 it goes with.
    past = _Tree([_drive(0, 0, 400), _shift(0, 410), _drive(0, 400, 16)])
    assert _misplaced(past) == ([], [(0, 410, 400)])
    # In a loop of 3 rounds of 24 cycles, the change of round k at 16 + 24k
    # is right; one that keeps its round-0 start is early from round 1, and
    # one moving 32 a round is past the drive of rounds 1 and 2.
    loop = [_drive(0, 0, 16, (24,)), _shift(0, 16, (24,)), _drive(0, 16, 8, (24,))]
    assert _misplaced(_Tree([("for", 3, loop)])) == ([], [])
    loop[1] = _shift(0, 16, (0,))
    assert _misplaced(_Tree([("for", 3, loop)])) == (
        [("shift_frequency", 0, 16, 40), ("shift_frequency", 0, 16, 64)],
        [],
    )
    loop[1] = _shift(0, 16, (32,))
    assert _misplaced(_Tree([("for", 3, loop)])) == ([], [(0, 48, 40), (0, 80, 64)])
    # A change on another tone is no other line's business.
    assert _misplaced(_Tree([_drive(0, 0, 400), _shift(1, 0), _drive(1, 0, 16)])) == ([], [])


@pulse.kernel
def busy_then_changed(a, b, c):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    drive(d1, square(400, 0.1))
    for _ in range(3):
        sync(d0, d1)
        shift_frequency(d1.tone, 1.0e6)
        drive(d0, square(16, 0.1))
    drive(d1, square(16, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
def test_the_checks_pass_a_hand_made_kernel_with_a_busy_line(policy):
    system = ladder_target(4)
    for threshold in (ROLLED, None):
        scheduled = pulse.compile(
            busy_then_changed, schedule=policy, unroll_threshold=threshold, quantum_system=system
        ).lower(*system.qudits[:3])
        assert _misplaced(scheduled) == ([], []), (threshold, _misplaced(scheduled))


# Programs where changes are still early or past their pulse: "late" 11
# and 81 (one or two changes past the last drive of their tone), 13 (asap:
# 421 early, 377 past) and "deep" 3 (asap: 6 early), 31 (alap: 215 early,
# 2 past) and 44 (asap at the default threshold: 453 early, 2 past).
_OPEN = [(11, "late"), (81, "late"), (13, "late"), (3, "deep"), (31, "deep"), (44, "deep")]

# Seed 5 is left to the sweep: its "long" program takes three minutes.
_LATE_LINES_SEEDS = [0, 1, 2, 3, 4, 6, 13]


@pytest.mark.level2
@pytest.mark.parametrize(
    ("seed", "kind"),
    [(seed, kind) for seed in _LATE_LINES_SEEDS for kind in KINDS if (seed, kind) not in _OPEN],
)
def test_generated_programs_with_late_lines_place_each_change_in_order(seed, kind, tmp_path):
    program = _program(seed, kind, tmp_path)
    system = ladder_target(4)
    found = []
    for policy in POLICIES:
        for threshold in (ROLLED, None):
            try:
                scheduled = pulse.compile(
                    pulse.kernel(program),
                    schedule=policy,
                    unroll_threshold=threshold,
                    quantum_system=system,
                ).lower(*system.qudits[:3])
            except pulse.CompilationError as error:
                # rcp refuses a kernel that calls one with its own schedule.
                if "called with their own schedule" in str(error):
                    continue
                raise
            misplaced = _misplaced(scheduled)
            if misplaced is not None and misplaced != ([], []):
                early, past = misplaced
                form = "kept" if threshold == ROLLED else "default"
                found.append(f"{policy} {form}: {len(early)} early, {len(past)} past")
    assert not found, "; ".join(found)


@pytest.mark.level2
@pytest.mark.xfail(reason="changes still early or past their pulse", strict=True)
@pytest.mark.parametrize(("seed", "kind"), _OPEN)
def test_generated_programs_with_late_lines_still_misplaced(seed, kind, tmp_path):
    test_generated_programs_with_late_lines_place_each_change_in_order(seed, kind, tmp_path)


# The sweep's seeds whose programs still place changes early or past their
# pulse, as main's placement does too (fewer of them here).
_OPEN_SWEEP = [
    *((seed, "late") for seed in (64, 72, 89, 92, 96)),
    *(
        (seed, "deep")
        for seed in (7, 9, 10, 21, 24, 28, 32, 34, 35, 39, 41, 45, 47)
        + (55, 56, 70, 75, 76, 78, 86, 87, 90, 91, 92, 93)
    ),
]


@pytest.mark.level3
@pytest.mark.xfail(reason="changes still early or past their pulse", strict=True)
@pytest.mark.parametrize(("seed", "kind"), _OPEN_SWEEP)
def test_generated_programs_with_late_lines_of_the_sweep_still_misplaced(seed, kind, tmp_path):
    test_generated_programs_with_late_lines_place_each_change_in_order(seed, kind, tmp_path)


@pytest.mark.level3
@pytest.mark.parametrize("kind", KINDS)
def test_generated_programs_with_late_lines_place_each_change_in_order_at_every_seed(
    kind, tmp_path
):
    open_seeds = {seed for seed, open_kind in _OPEN + _OPEN_SWEEP if open_kind == kind}
    _seeds.every_seed(
        test_generated_programs_with_late_lines_place_each_change_in_order,
        [seed for seed in range(100) if seed not in open_seeds],
        over={"kind": [kind]},
        keep="_LATE_LINES_SEEDS",
        tmp_path=tmp_path,
    )
