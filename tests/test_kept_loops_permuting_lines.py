# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kept loop whose rounds hand the lines they carry on to each other: round
k + 1 plays on slot i the line round k played on slot perm[i] (`a, b = b, a`
for two lines, a rotation of three, two swaps of four, a swap and a rotation
of five). Every line is back in its place after the permutation's order of
rounds.

The schedule passes, and everything that reads their schedule, take a value
a loop carries to be a version of the one it starts from. Such loops were
refused for overlaps that the same loop written out does not have, gave
other events than written out (a round's pulses listed on the line the
first round played them on), and gave other schedules where repeated
rounds were left out than where every round was walked.

Each case gives the events of the same rounds written out, under every
policy, and the same events with repeated rounds left out as walked. The
library reads CUDAQ_PULSE_TEST_WALK_LOOPS once, as it loads: the walked side
runs in a process of its own. At 10**9 rounds each schedules in bounded time
and memory.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from cudaq_pulse._native import _cudaq_pulse_native as native

from tests import _child

assert "CUDAQ_PULSE_TEST_WALK_LOOPS" not in os.environ or __name__ == "__main__"

ROOT = Path(__file__).parent.parent
_D, _R, _T, _W = "!pulse.drive_line", "!pulse.readout_line", "!pulse.tone", "!pulse.waveform"

# name: lines, their pulse lengths and the waits after them, the
# permutation, rounds, the order of the lines in a round, holds before the
# loop, rounds of a loop around it, and a drive after it.
CASES = {
    # Refused under alap for an overlap; under asap and rcp, a round's
    # pulses were listed on the line the first round played them on.
    "swap_of_two": dict(lens=[4, 8], perm=[1, 0], rounds=3),
    "swap_of_two_odd_rounds": dict(lens=[4, 8], perm=[1, 0], rounds=63, after=True),
    # Refused where rounds are left out, accepted walked.
    "rotation_of_three_after_a_hold": dict(
        lens=[8, 8, 8], perm=[1, 2, 0], rounds=12, order=[0, 2, 1], holds=[0, 0, 20]
    ),
    "rotation_of_three_with_waits": dict(
        lens=[16, 20, 24],
        waits=[1, 0, 3],
        perm=[1, 2, 0],
        rounds=64,
        order=[0, 2, 1],
        holds=[0, 0, 250],
        after=True,
    ),
    "two_swaps_of_four": dict(lens=[4, 8, 12, 16], perm=[1, 0, 3, 2], rounds=65, after=True),
    "rotation_of_four": dict(
        lens=[4, 8, 12, 20], perm=[1, 2, 3, 0], rounds=67, holds=[50, 0, 0, 0]
    ),
    # Back in place every 6 rounds: 101 = 16 * 6 + 5.
    "swap_and_rotation_of_five": dict(
        lens=[4, 8, 12, 16, 20], perm=[1, 0, 3, 4, 2], rounds=101, after=True
    ),
    # The loop around sees its lines where the inner rounds left them: 5
    # rotations of three leave them rotated twice.
    "rotation_in_a_loop": dict(lens=[4, 8, 12], perm=[1, 2, 0], rounds=5, outer=3, after=True),
    # Readout lines swapped every round, with a drive line that stays; and
    # a readout line that stays while two drive lines swap.
    "readout_lines_swapped": dict(
        lens=[8, 12, 16], perm=[0, 2, 1], reads=[False, True, True], rounds=33, after=True
    ),
    "readout_line_in_place": dict(
        lens=[8, 4, 12], perm=[1, 0, 2], reads=[False, False, True], rounds=65, outer=2
    ),
    "lines_that_stay_in_a_loop_that_swaps": dict(
        lens=[4, 12, 8], perm=[0, 2, 1], rounds=64, outer=2, holds=[0, 100, 0], after=True
    ),
}

POLICIES = [
    ("asap", {}),
    ("alap", {}),
    ("rcp", {"max_drives": 1, "max_readouts": 1}),
    ("rcp", {"max_drives": 2, "max_readouts": 1}),
    ("alap_rcp", {"max_drives": 1, "max_readouts": 1}),
    ("alap_rcp", {"max_drives": 2, "max_readouts": 1, "switch_penalty": 2}),
]


def program(name: str | dict, written: bool = False, rounds: int | None = None) -> str:
    """The case `name` (of CASES, or the case itself) as MLIR: its loop
    kept, or its rounds written out."""
    case = CASES[name] if isinstance(name, str) else name
    lens, perm = case["lens"], case["perm"]
    k = len(lens)
    waits = case.get("waits", [0] * k)
    holds = case.get("holds", [0] * k)
    order = case.get("order", list(range(k)))
    n = case["rounds"] if rounds is None else rounds
    outer = case.get("outer", 0)
    # A readout line in place of a drive line, read every round.
    reads = case.get("reads", [False] * k)
    kind = [_R if r else _D for r in reads]
    text = ""
    for i in range(k):
        fetch = "get_readout_line" if reads[i] else "get_drive_line"
        text += (
            f"    %q{i} = pulse.qudit_alloc {{qudit = {i} : i64}} : !pulse.qudit\n"
            f"    %l{i}, %t{i} = pulse.{fetch} %q{i} : (!pulse.qudit) -> ({kind[i]}, {_T})\n"
            f"    %n{i} = arith.constant {lens[i]} : i64\n"
            f"    %w{i} = pulse.square %n{i}, %amp, %z : i64, f64, f64 -> {_W}\n"
            f"    %i{i} = arith.constant {waits[i]} : i64\n"
            f"    %p{i} = pulse.duration_from_int %i{i} : (i64) -> !pulse.duration\n"
        )
    start = []
    for i in range(k):
        if holds[i]:
            text += (
                f"    %hn{i} = arith.constant {holds[i]} : i64\n"
                f"    %hp{i} = pulse.duration_from_int %hn{i} : (i64) -> !pulse.duration\n"
                f"    %h{i} = pulse.wait %l{i}, %hp{i} : "
                f"({kind[i]}, !pulse.duration) -> {kind[i]}\n"
            )
            start.append((f"%h{i}", f"%t{i}"))
        else:
            start.append((f"%l{i}", f"%t{i}"))
    types = ", ".join(f"{kind[i]}, {_T}" for i in range(k))

    def round_of(tag: str, indent: str, lines: list) -> tuple[str, list]:
        body = ""
        for i in order:
            line, tone = lines[i]
            if reads[i]:
                body += (
                    f"{indent}%d{tag}_{i}, %u{tag}_{i}, %m{tag}_{i} = pulse.readout {line}, "
                    f"%w{i}, {tone}, iq : {_R}, {_W}, {_T} -> {_R}, {_T}, !pulse.measurement\n"
                )
            else:
                body += (
                    f"{indent}%d{tag}_{i}, %u{tag}_{i} = pulse.drive {line}, %w{i}, {tone} : "
                    f"{_D}, {_W}, {_T} -> {_D}, {_T}\n"
                )
            body += (
                f"{indent}%e{tag}_{i} = pulse.wait %d{tag}_{i}, %p{i} : "
                f"({kind[i]}, !pulse.duration) -> {kind[i]}\n"
            )
        return body, [(f"%e{tag}_{perm[i]}", f"%u{tag}_{perm[i]}") for i in range(k)]

    def loop(tag: str, indent: str, lines: list) -> tuple[str, list]:
        if written:
            body = ""
            for r in range(n):
                more, lines = round_of(f"{tag}r{r}", indent, lines)
                body += more
            return body, lines
        carried = ", ".join(
            f"%a{tag}{i} = {lines[i][0]}, %b{tag}{i} = {lines[i][1]}" for i in range(k)
        )
        body, out = round_of(tag, indent + "  ", [(f"%a{tag}{i}", f"%b{tag}{i}") for i in range(k)])
        yielded = ", ".join(x for pair in out for x in pair)
        return (
            f"{indent}%o{tag}:{2 * k} = scf.for %i{tag} = %c0 to %cn step %c1 "
            f"iter_args({carried}) -> ({types}) {{\n{body}"
            f"{indent}  scf.yield {yielded} : {types}\n{indent}}}\n",
            [(f"%o{tag}#{2 * i}", f"%o{tag}#{2 * i + 1}") for i in range(k)],
        )

    if outer and written:
        ends = start
        for o in range(outer):
            body, ends = loop(f"x{o}_", "    ", ends)
            text += body
    elif outer:
        carried = ", ".join(f"%A{i} = {start[i][0]}, %B{i} = {start[i][1]}" for i in range(k))
        body, out = loop("x", "      ", [(f"%A{i}", f"%B{i}") for i in range(k)])
        yielded = ", ".join(x for pair in out for x in pair)
        text += (
            f"    %O:{2 * k} = scf.for %j = %c0 to %cm step %c1 "
            f"iter_args({carried}) -> ({types}) {{\n"
            f"{body}      scf.yield {yielded} : {types}\n    }}\n"
        )
        ends = [(f"%O#{2 * i}", f"%O#{2 * i + 1}") for i in range(k)]
    else:
        body, ends = loop("x", "    ", start)
        text += body
    if case.get("after"):
        text += (
            f"    %f, %g = pulse.drive {ends[0][0]}, %w0, {ends[0][1]} : "
            f"{_D}, {_W}, {_T} -> {_D}, {_T}\n"
        )
    lines = ", ".join(
        f"#pulse.line<{'readout' if reads[i] else 'drive'}, qudits = [{i}], controller = 0>"
        for i in range(k)
    )
    return f"""module attributes {{pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000, lines = [{lines}]>}} {{
  func.func @kernel() {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant {n} : index
    %cm = arith.constant {outer or 1} : index
    %amp = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
{text}    return
  }}
}}
"""


def events(text: str, policy: str, limits: dict) -> list:
    """The sorted events of `text` scheduled under `policy`, which
    pulse-verify accepts, or the refusal."""
    try:
        module = native.MLIRPipeline().parse_to_module(text)
        module.schedule(policy, **limits)
        module.run_passes(["pulse-verify"])
        return sorted(list(event) for event in module.events())
    except RuntimeError as error:
        return ["refused", str(error)[:300]]


_FILES = ROOT / "tests" / "permuting_lines_cases"
_BLOCK_CASES = ["block_in_loop", "block_loop_in_loop"]


def all_events() -> list:
    texts = [program(name) for name in sorted(CASES)]
    texts += [(_FILES / f"{name}.mlir").read_text() for name in _BLOCK_CASES]
    return [events(text, p, lim) for text in texts for p, lim in POLICIES]


def _run(code: str, env: dict | None = None, timeout: int = 600) -> str:
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=path, **(env or {})),
        timeout=timeout,
    )
    assert run.returncode == 0, f"the child exited {run.returncode}: {run.stderr[-2000:]}"
    return run.stdout.splitlines()[-1]


# Under rcp on two lanes, the rotation after a hold is refused at 12 rounds
# (at 9 to 15; accepted at 24 and more): its rounds of three are scheduled
# with the ops of a line moving by different periods, which pulse-verify
# refuses.
# The same loop written with its lines in place (three rounds a round, no
# permutation) is refused alike, before this fix as after it.
_REFUSED_IN_PLACE_TOO = {("rotation_of_three_after_a_hold", "rcp", 2)}


def _cases() -> list:
    return [
        pytest.param(
            name,
            policy,
            limits,
            id=f"{policy}-limits{index}-{name}",
            marks=[pytest.mark.xfail(reason="refused with lines in place too", strict=True)]
            if (name, policy, limits.get("max_drives")) in _REFUSED_IN_PLACE_TOO
            else [],
        )
        for index, (policy, limits) in enumerate(POLICIES)
        for name in sorted(CASES)
    ]


@pytest.mark.parametrize(("name", "policy", "limits"), _cases())
def test_kept_gives_the_events_written_out(name, policy, limits):
    kept = events(program(name), policy, limits)
    assert kept[0] != "refused", kept
    assert kept == events(program(name, written=True), policy, limits)


def test_rounds_left_out_give_the_events_walked():
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, __file__],
        env=dict(os.environ, PYTHONPATH=path, CUDAQ_PULSE_TEST_WALK_LOOPS="1"),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
        cwd=ROOT,
    )
    walked = json.loads(run.stdout)
    names = [(name, p, lim) for name in [*sorted(CASES), *_BLOCK_CASES] for p, lim in POLICIES]
    differ = [n for n, a, b in zip(names, all_events(), walked, strict=True) if a != b]
    assert not differ, differ


def verdicts(rounds: int) -> list[str]:
    """pulse-verify's verdict on each case at `rounds` rounds, under each
    policy."""
    found = []
    for name in sorted(CASES):
        text = program(name, rounds=rounds)
        for policy, limits in POLICIES:
            try:
                module = native.MLIRPipeline().parse_to_module(text)
                module.schedule(policy, **limits)
                module.run_passes(["pulse-verify"])
                found.append(f"{name} {policy}: accepted")
            except RuntimeError as error:
                found.append(f"{name} {policy}: {str(error)[:200]}")
    return found


def test_each_case_schedules_10_9_rounds_in_bounded_time_and_memory():
    code = _child.limits(60, 600)
    code += "import json\nfrom tests.test_kept_loops_permuting_lines import verdicts\n"
    code += "print(json.dumps(verdicts(10**9)))\n"
    found = json.loads(_run(code, timeout=240))
    assert all(line.endswith(": accepted") for line in found), found


def _cycles(*lengths: int) -> list[int]:
    """A permutation of cycles of `lengths` lines, each a rotation."""
    perm, first = [], 0
    for length in lengths:
        perm += [first + (i + 1) % length for i in range(length)]
        first += length
    return perm


def test_a_loop_back_in_place_every_210_rounds_gives_the_events_written_out():
    """Cycles of 2, 3, 5 and 7 lines: back in place every 210 rounds, which
    the passes write out as one round of a kept loop."""
    case = dict(lens=[4 + 4 * (i % 3) for i in range(17)], perm=_cycles(2, 3, 5, 7), rounds=423)
    kept = events(program(case), "asap", {})
    assert kept[0] != "refused", kept
    assert kept == events(program(case, written=True), "asap", {})


def test_a_loop_back_in_place_past_the_rounds_written_together_is_refused():
    """Cycles of 3, 4, 5, 7 and 11 lines: back in place every 4620 rounds,
    more than the passes write out together. Refused, naming the rounds."""
    case = dict(lens=[4] * 30, perm=_cycles(3, 4, 5, 7, 11), rounds=10**6)
    refused = events(program(case), "asap", {})
    assert refused[0] == "refused" and "every 4620 rounds" in refused[1], refused


@pytest.mark.parametrize(("policy", "limits"), POLICIES[:2])
def test_a_swap_in_a_block_in_a_kept_loop_gives_the_events_written_out(policy, limits):
    """The round of a kept loop is a schedule block that holds a kept loop
    swapping two lines an odd number of times: each round of the outer loop
    starts on the other line."""
    kept = events((_FILES / "block_in_loop.mlir").read_text(), policy, limits)
    assert kept[0] != "refused", kept
    assert kept == events((_FILES / "block_in_loop_written.mlir").read_text(), policy, limits)


def test_a_branch_whose_arms_bind_a_line_differently_is_refused():
    refused = events((_FILES / "branch_arms_bind_differently.mlir").read_text(), "asap", {})
    assert refused[0] == "refused" and "bind it differently" in refused[1], refused


def test_a_swap_in_a_loop_in_a_block_in_a_kept_loop_gives_the_events_written_out():
    """A kept loop whose round is a schedule block holding a loop around a
    loop that swaps two lines an odd number of times."""
    for policy, limits in POLICIES[:2]:
        kept = events((_FILES / "block_loop_in_loop.mlir").read_text(), policy, limits)
        assert kept[0] != "refused", kept
        written = (_FILES / "block_loop_in_loop_written.mlir").read_text()
        assert kept == events(written, policy, limits)


@pytest.mark.parametrize("name", ["block_branch_swaps_in_one_arm", "branch_block_swaps_in_one_arm"])
def test_a_swap_in_one_arm_of_a_branch_in_a_kept_loop_is_refused(name):
    refused = events((_FILES / f"{name}.mlir").read_text(), "asap", {})
    assert refused[0] == "refused" and "bind it differently" in refused[1], refused


def test_a_swap_with_bounds_apart_past_63_bits_is_refused_for_its_length():
    """Its rounds fit in 64 bits though its bounds' distance does not as a
    signed number: counted right, and refused as running past the program
    clock, not for its trip count or memory."""
    refused = events((_FILES / "bounds_apart_past_63_bits.mlir").read_text(), "asap", {})
    assert refused[0] == "refused" and "cycles of the program clock" in refused[1], refused


def _nested_branches(depth: int) -> str:
    """A kept loop of 3 rounds, each a readout and `depth` branches on its
    bit, each in the first arm of the one before, a drive at the bottom."""
    ty = f"{_D}, {_T}, {_D}, {_T}, {_R}, {_T}"
    lines = []

    def level(d: int, carried: list[str], indent: str) -> list[str]:
        if d == 0:
            lines.append(
                f"{indent}%d{d}, %u{d} = pulse.drive {carried[0]}, %w, {carried[1]}"
                f" : {_D}, {_W}, {_T} -> {_D}, {_T}"
            )
            return [f"%d{d}", f"%u{d}", *carried[2:]]
        lines.append(f"{indent}%f{d}:6 = scf.if %bit -> ({ty}) {{")
        inner = level(d - 1, carried, indent + "  ")
        lines.append(f"{indent}  scf.yield {', '.join(inner)} : {ty}")
        lines.append(f"{indent}}} else {{")
        lines.append(
            f"{indent}  %e{d}, %v{d} = pulse.drive {carried[0]}, %w, {carried[1]}"
            f" : {_D}, {_W}, {_T} -> {_D}, {_T}"
        )
        lines.append(f"{indent}  scf.yield %e{d}, %v{d}, {', '.join(carried[2:])} : {ty}")
        lines.append(f"{indent}}}")
        return [f"%f{d}#{i}" for i in range(6)]

    out = level(depth, ["%a0", "%a1", "%a2", "%a3", "%r", "%rt"], "      ")
    body = "\n".join(lines)
    drive = "#pulse.line<drive, qudits = [{}], controller = 0>"
    system = ", ".join(
        [drive.format(0), drive.format(1), "#pulse.line<readout, qudits = [2], controller = 0>"]
    )
    return f"""module attributes {{pulse.control_system = #pulse.control_system<
    clock_period_fs = 1000000, lines = [{system}]>}} {{
  func.func @kernel() {{
    %q0 = pulse.qudit_alloc {{qudit = 0 : i64}} : !pulse.qudit
    %l0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({_D}, {_T})
    %q1 = pulse.qudit_alloc {{qudit = 1 : i64}} : !pulse.qudit
    %l1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({_D}, {_T})
    %q2 = pulse.qudit_alloc {{qudit = 2 : i64}} : !pulse.qudit
    %l2, %t2 = pulse.get_readout_line %q2 : (!pulse.qudit) -> ({_R}, {_T})
    %n = arith.constant 4 : i64
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> {_W}
    %lb = arith.constant 0 : index
    %ub = arith.constant 3 : index
    %step = arith.constant 1 : index
    %o:6 = scf.for %i = %lb to %ub step %step iter_args(%a0 = %l0, %a1 = %t0, %a2 = %l1, %a3 = %t1,
        %a4 = %l2, %a5 = %t2) -> ({ty}) {{
      %r, %rt, %m = pulse.readout %a4, %w, %a5, iq
          : {_R}, {_W}, {_T} -> {_R}, {_T}, !pulse.measurement
      %bit = pulse.is_set %m : !pulse.measurement -> i1
{body}
      scf.yield {", ".join(out)} : {ty}
    }}
    return
  }}
}}
"""


def test_branches_nested_40_deep_schedule_in_well_under_a_second():
    """Each branch on the way back from a carried line is walked once."""
    text = _nested_branches(40)
    start = time.perf_counter()
    scheduled = events(text, "asap", {})
    assert scheduled[0] != "refused", scheduled
    assert time.perf_counter() - start < 1.0


def test_fewer_rounds_than_the_permutation_needs_are_written_out():
    """Back in place every 4620 rounds, but the loop has 2: those are
    written out, not refused."""
    case = dict(lens=[4] * 30, perm=_cycles(3, 4, 5, 7, 11), rounds=2)
    kept = events(program(case), "asap", {})
    assert kept[0] != "refused", kept
    assert kept == events(program(case, written=True), "asap", {})


if __name__ == "__main__":
    print(json.dumps(all_events()))
