# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The walk's tree (``read(module).tree()``, tests/test_program_tree.py) of
a program that holds a coupling line.

- ``lines`` lists each coupling line as ``("coupling", qudits)``, the
  qudits it acts on as ``lowered.lines`` gives them; a drive or readout
  line stays ``(role, qudit)``.
- A pulse on a coupling line with no tone is a ``"drive"`` node of tone
  -1, at the line's index; a wait or sync on the line names it as any line.
  No pulse is left out.
- The tree of a program without a coupling line is what it was, also in a
  process that has read one with a coupling line.
- A backend is given a program with a coupling line only when it says
  ``coupling_lines = True`` (``backends._program_tree``); the exports keep
  refusing it.

The programs are compiled for a quantum system with no control system, the
only way such a program compiles today.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import backends
from cudaq_pulse.backends._walk_native import read
from cudaq_pulse.ops import (
    drive,
    gaussian,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
    wait,
)

from tests.test_coupling_lines_kernel import POLICIES, QS, A, D, detune

_ROOT = Path(__file__).resolve().parent.parent

# ── Helpers ─────────────────────────────────────────────────────────────────


def tree_of(lowered: Any) -> tuple[Any, ...]:
    return read(lowered._module).tree()


def written_out(nodes: list[Any], depth: int = 0, rounds: tuple[int, ...] = ()) -> list[Any]:
    """The drives, readouts and waits of *nodes* as ``(kind, line, start,
    duration)``, every round of every loop written out; both arms of a
    branch, in order."""
    out: list[Any] = []
    for node in nodes:
        kind = node[0]
        if kind in ("drive", "readout", "wait"):
            _, _, line, _, start, duration, shifts, _ = node[:8]
            at = start + sum(shift * k for shift, k in zip(shifts, rounds, strict=True))
            out.append((kind, line, at, duration))
        elif kind == "for":
            for k in range(node[1]):
                out += written_out(node[2], depth + 1, (*rounds, k))
        elif kind == "if":
            out += written_out(node[1], depth, rounds) + written_out(node[2], depth, rounds)
    return out


def bare(tree: Any) -> Any:
    """A tree ``backends._program_tree`` gave, without the waveform and
    amplitude it appends to each pulse of no tone on a coupling line: the
    walk's own tree."""

    def strip(nodes: list[Any]) -> list[Any]:
        out: list[Any] = []
        for node in nodes:
            if node[0] == "drive" and len(node) == 10:
                out.append(node[:8])
            elif node[0] == "for":
                out.append((node[0], node[1], strip(node[2])))
            elif node[0] == "if":
                out.append((node[0], strip(node[1]), strip(node[2])))
            else:
                out.append(node)
        return out

    return (tree[0], strip(tree[1]), {k: strip(v) for k, v in tree[2].items()}, *tree[3:])


def nodes_of(nodes: list[Any], kinds: tuple[str, ...]) -> list[Any]:
    """The nodes of *kinds* in *nodes*, loops and branches included."""
    out: list[Any] = []
    for node in nodes:
        if node[0] in kinds:
            out.append(node)
        if node[0] == "for":
            out += nodes_of(node[2], kinds)
        elif node[0] == "if":
            out += nodes_of(node[1], kinds) + nodes_of(node[2], kinds)
    return out


def events(lowered: Any) -> list[Any]:
    return [(e.kind, e.line, e.start_cycles, e.duration_cycles) for e in lowered.schedule]


def as_rows(lines: list[Any]) -> list[Any]:
    """The tree's lines as ``(role, qudits)``, as ``lowered.lines`` has them."""
    return [(role, at if isinstance(at, tuple) else (at,)) for role, at in lines]


@pulse.kernel
def train(a, d):
    ca, pair, da = get_coupling_line(a), get_coupling_line(a, d), get_drive_line(d)
    for _ in range(12):
        drive(ca, square(8, 0.05))
        wait(ca, 4)
        drive(da, gaussian(16, 0.1, 4.0))
        sync(ca, pair, da)
        drive(pair, square(6, -0.1))


@pulse.kernel
def conditioned(a):
    c, r = get_coupling_line(a), get_readout_line(a)
    if readout(r, square(40, 0.05)):
        drive(c, square(20, 0.2))
    drive(c, square(20, -0.2))


@pulse.kernel
def plain(a):
    da, r = get_drive_line(a), get_readout_line(a)
    for _ in range(3):
        drive(da, gaussian(40, 0.2, 10.0))
        sync(da, r)
        readout(r, square(40, 0.05))


# ── The tree ────────────────────────────────────────────────────────────────


@pytest.mark.level0
def test_the_tree_of_a_program_with_coupling_lines():
    lowered = detune.lower(A, D, 0.31)
    lines, nodes, definitions = tree_of(lowered)
    # a's own line, the pair's line, a's drive line; the pair named by its
    # qudits in the system's order, as the program's table names them.
    assert lines == [("coupling", (0,)), ("coupling", (0, 1)), ("drive", 0)]
    assert as_rows(lines) == [(line.role, line.qudits) for line in lowered.lines]
    assert definitions == {}
    drives = nodes_of(nodes, ("drive",))
    # The pulses on coupling lines: drives of no tone, on their lines; the
    # drive line's pulse at its own tone.
    assert [(n[2], n[3]) for n in drives] == [(0, -1), (2, 2), (1, -1)]
    (waited,) = nodes_of(nodes, ("wait",))
    assert waited[2] == 1
    (synced,) = nodes_of(nodes, ("sync",))
    assert synced[2] == [0, 1, 2]
    assert written_out(nodes) == events(lowered)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_tree_written_out_is_the_schedule(policy):
    lowered = pulse.compile(detune, quantum_system=QS, schedule=policy).lower(A, D, 0.31)
    assert written_out(tree_of(lowered)[1]) == events(lowered)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_rolled_loop_of_coupling_pulses(policy):
    rolled = pulse.compile(train, quantum_system=QS, schedule=policy, unroll_threshold=0)
    unrolled = pulse.compile(train, quantum_system=QS, schedule=policy, unroll_threshold=10**6)
    lowered = rolled.lower(A, D)
    lines, nodes, _ = tree_of(lowered)
    assert lines == [("coupling", (0,)), ("coupling", (0, 1)), ("drive", 1)]
    # One loop holds every pulse once (under alap a round may be written out
    # before it); written out, twelve rounds of four.
    (loop,) = [node for node in nodes if node[0] == "for"]
    assert len(written_out(nodes)) == 12 * 4
    assert [(n[0], n[2], n[3]) for n in nodes_of(loop[2], ("drive", "wait"))] == [
        ("drive", 0, -1),
        ("wait", 0, -1),
        ("drive", 2, 2),
        ("drive", 1, -1),
    ]
    assert written_out(nodes) == events(lowered)
    assert sorted(written_out(nodes)) == sorted(events(unrolled.lower(A, D)))
    # Written out, the same program has the same lines and pulses.
    flat_lines, flat, _ = tree_of(unrolled.lower(A, D))
    assert flat_lines == lines
    assert written_out(flat) == events(unrolled.lower(A, D))


def test_a_measured_branch_holds_its_coupling_pulse():
    lowered = conditioned.lower(A)
    lines, nodes, _ = tree_of(lowered)
    assert lines == [("coupling", (0,)), ("readout", 0)]
    (branch,) = nodes_of(nodes, ("if",))
    assert [(n[0], n[2], n[3]) for n in branch[1]] == [("drive", 0, -1)]
    assert branch[2] == []
    after = [node for node in nodes if node[0] == "drive"]
    assert [(n[2], n[3]) for n in after] == [(0, -1)]
    assert sorted(written_out(nodes)) == sorted(events(lowered))


@pytest.mark.parametrize("kernel, args", [(detune, (A, D, 0.31)), (train, (A, D))])
def test_no_pulse_on_a_coupling_line_is_left_out(kernel, args):
    lowered = pulse.compile(kernel, quantum_system=QS, unroll_threshold=0).lower(*args)
    text = lowered.mlir()
    _, nodes, _ = tree_of(lowered)
    baseband = [n for n in nodes_of(nodes, ("drive",)) if n[3] == -1]
    assert len(baseband) == text.count("pulse.drive_baseband ")
    assert len(nodes_of(nodes, ("drive", "readout", "wait"))) == sum(
        f"pulse.{op} " in line
        for line in text.splitlines()
        for op in ("drive", "drive_baseband", "readout", "wait")
    )


def test_a_pickled_program_reads_the_same():
    lowered = detune.lower(A, D, 0.31)
    back = pickle.loads(pickle.dumps(lowered))
    assert tree_of(back) == tree_of(lowered)


def test_a_program_without_coupling_lines_reads_as_before_one_with_them():
    """In a fresh process: the tree of a program without a coupling line,
    read before any program with one is made, again after one is read, and
    pickled, is the same tree; its lines are ``(role, qudit)``."""
    code = (
        "import pickle, cudaq_pulse as pulse\n"
        "from cudaq_pulse.backends._walk_native import read\n"
        "from tests.test_program_tree_coupling import plain, detune, A, D\n"
        "before = read(plain.lower(A)._module).tree()\n"
        "coupled = read(detune.lower(A, D, 0.31)._module).tree()\n"
        "after = read(plain.lower(A)._module).tree()\n"
        "again = read(pickle.loads(pickle.dumps(plain.lower(A)))._module).tree()\n"
        "assert coupled[0][0] == ('coupling', (0,)), coupled[0]\n"
        "assert before == after == again, (before, after, again)\n"
        "assert all(isinstance(q, int) for _, q in before[0]), before[0]\n"
        "print('same')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=_ROOT, check=False
    )
    assert out.stdout.strip() == "same", out.stderr


# ── Backends ────────────────────────────────────────────────────────────────


class Sequencer:
    """A sequencer backend reading the tree: one instruction per pulse and
    wait, each on its output; a coupling line has an output of its own and
    plays its samples there."""

    name = "sequencer"

    def __init__(self, coupling_lines: Any = True) -> None:
        if coupling_lines is not None:
            self.coupling_lines = coupling_lines

    def emit(self, tree: tuple[Any, ...]) -> list[str]:
        lines, nodes, _ = tree
        out = []
        for kind, _, line, tone, start, duration, *_ in nodes_of(
            nodes, ("drive", "readout", "wait")
        ):
            role, at = lines[line]
            output = f"{role}{at}"
            what = "baseband" if tone < 0 else f"tone {tone}"
            out.append(
                f"{start:>4} {output} {kind} {duration}" + (f" {what}" if kind != "wait" else "")
            )
        return out


def test_a_backend_that_plays_coupling_lines_is_given_them():
    lowered = detune.lower(A, D, 0.31)
    tree = backends._program_tree(Sequencer(), lowered)
    assert bare(tree) == tree_of(lowered)
    # Each pulse of no tone on a coupling line carries its waveform and
    # amplitude, as the controller export gives a drive's.
    baseband = [n for n in nodes_of(tree[1], ("drive",)) if n[3] == -1]
    assert [n[8]["shape"] for n in baseband] == ["square", "square"]
    assert all(n[9]["im"] == 0.0 for n in baseband)
    assert Sequencer().emit(tree) == [
        "   0 coupling(0,) drive 120 baseband",
        "  80 drive0 drive 40 tone 2",
        "  80 coupling(0, 1) wait 40",
        " 120 coupling(0, 1) drive 40 baseband",
    ]
    # The exports keep refusing the program.
    with pytest.raises(pulse.UnsupportedError, match="holds a coupling line"):
        lowered.export_to_controller()


@pytest.mark.parametrize("says", [None, False, 1, "yes"])
def test_any_other_backend_is_refused_by_name(says):
    lowered = detune.lower(A, D, 0.31)
    with pytest.raises(backends.IncompatibleBackendError) as refused:
        backends._program_tree(Sequencer(coupling_lines=says), lowered)
    message = str(refused.value)
    assert "backend 'sequencer' does not play coupling lines" in message
    assert "line 0, ('coupling', (0,))" in message
    assert "coupling_lines = True" in message
    # A program without a coupling line is given to any backend.
    lowered = plain.lower(A)
    assert bare(backends._program_tree(Sequencer(coupling_lines=says), lowered)) == tree_of(lowered)


@pulse.kernel
def params(a, d, amplitude: float, gap: float):
    ca, pair, da = get_coupling_line(a), get_coupling_line(a, d), get_drive_line(a)
    drive(ca, square(40, amplitude))
    wait(pair, gap * pulse.ns)
    drive(da, gaussian(40, 0.2, 10.0))
    sync(ca, pair, da)
    drive(pair, square(40, -0.1))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_backend_reads_the_module_the_schedule_reads(policy):
    """A program whose wait length is bound when it is lowered is read from
    the module its schedule reads, not the one it was compiled as."""
    lowered = pulse.compile(params, quantum_system=QS, schedule=policy).lower(A, D, 0.31, 12.0)
    assert lowered.rescheduled or lowered.carriers
    tree = backends._program_tree(Sequencer(), lowered)
    assert written_out(tree[1]) == events(lowered)
    (waited,) = nodes_of(tree[1], ("wait",))
    assert waited[5] == 24


@pulse.kernel
def sync_only(a, d):
    c, da = get_coupling_line(a, d), get_drive_line(a)
    drive(da, square(40, 0.1))
    sync(c, da)
    drive(da, square(40, 0.1))


def test_a_program_that_only_syncs_on_a_coupling_line_holds_one():
    with pytest.raises(backends.IncompatibleBackendError) as refused:
        backends._program_tree(Sequencer(coupling_lines=None), sync_only.lower(A, D))
    assert "this program holds one (line 0, ('coupling', (0, 1)))" in str(refused.value)


def test_a_backend_with_no_name_is_named_by_its_class():
    backend = Sequencer(coupling_lines=None)
    backend.name = None  # type: ignore[assignment]
    with pytest.raises(backends.IncompatibleBackendError, match="backend 'Sequencer' does not"):
        backends._program_tree(backend, detune.lower(A, D, 0.31))
