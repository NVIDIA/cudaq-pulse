# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``backends._drive_tones(backend, scheduled)``: the drives whose tone is
not their own line's tone, read where the scheduled module is.

- ``lines`` are the tree's lines (``backends._program_tree``).
- ``drives`` are the tree's drive nodes whose tone (element 3) is not their
  line (element 2), in the order of the program, each with the rounds of
  the loops and the arms of the branches around it. An empty list says
  every drive plays its own line's tone.
- A drive in a function a kept call runs is given in the caller's numbers,
  where the tree gives only its place among the function's arguments.
- A program that holds a coupling line or moves qudits is read through the
  tree, which also refuses a backend that does not play such lines.
"""

from __future__ import annotations

import threading
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import backends
from cudaq_pulse.backends._walk_native import read

from tests import test_program_tree as program_tree
from tests.test_program_tree_coupling import A, D, Sequencer, detune, plain

SYSTEM = pulse.quantum_system("transmon_lattice:2")


def off_line(
    nodes: list[Any], trips: tuple[Any, ...] = (), arms: tuple[bool, ...] = ()
) -> list[Any]:
    """The drive nodes of tree *nodes* whose tone is not their line, with
    the rounds and arms around them: what ``_drive_tones`` lists."""
    out: list[Any] = []
    for node in nodes:
        if node[0] == "drive" and not (node[3] == node[2] and node[2] >= 0):
            out.append((node, trips, arms))
        elif node[0] == "for":
            out += off_line(node[2], (*trips, node[1]), arms)
        elif node[0] == "if":
            out += off_line(node[1], trips, (*arms, True))
            out += off_line(node[2], trips, (*arms, False))
    return out


def through_calls(tree: tuple[Any, ...]) -> list[Any]:
    """The drive nodes of *tree* with each call's function read in the
    caller's numbers, for a program whose calls pass each line with its own
    tone (a tone's place among the arguments is its line's place)."""
    _, nodes, definitions = tree

    def walk(nodes: list[Any], call: Any) -> list[Any]:
        out: list[Any] = []
        for node in nodes:
            if node[0] == "drive":
                if call is not None:
                    taken, at, outer = call
                    node = (
                        "drive",
                        node[1],
                        taken[node[2]],
                        taken[node[3]],
                        at + node[4],
                        node[5],
                        [*outer, *node[6]],
                        node[7],
                    )
                out.append(node)
            elif node[0] == "for":
                out += walk(node[2], call)
            elif node[0] == "call":
                out += walk(definitions[node[1]], (node[4], node[2], node[3]))
        return out

    return walk(nodes, None)


def drive_tones(module: Any) -> Any:
    found = module.drive_tones()
    assert found is not None
    return found


# ── The same as the tree ───────────────────────────────────────────────────


@pulse.kernel
def cross(a, b):
    d0 = get_drive_line(a)
    d1 = get_drive_line(b)
    drive(d0, gaussian(duration=48, amplitude=0.05, sigma=12.0))
    drive(d0, gaussian(duration=48, amplitude=0.05, sigma=12.0), tone=d1.tone)
    for _ in range(5):
        drive(d1, gaussian(duration=48, amplitude=0.05, sigma=12.0), tone=d0.tone)


@pulse.kernel
def ef_in_arm(a):
    d = get_drive_line(a)
    r = get_readout_line(a)
    ef = d.tones[(1, 2)]
    for _ in range(3):
        sync(d, r)
        bit = readout(r, square(200, 0.05))
        sync(d, r)
        if bit:
            drive(d, gaussian(duration=48, amplitude=0.04, sigma=12.0), tone=ef)
        else:
            drive(d, gaussian(duration=48, amplitude=0.05, sigma=12.0))


def _cross() -> Any:
    return pulse.compile(cross, quantum_system=SYSTEM).lower(*SYSTEM.qudits)._module


def _ef_in_arm() -> Any:
    return pulse.compile(ef_in_arm, quantum_system=SYSTEM).lower(SYSTEM.qudits[0])._module


PROGRAMS = {**program_tree.SIX, "cross": _cross, "ef_in_arm": _ef_in_arm}


@pytest.mark.parametrize("name", PROGRAMS)
def test_the_drives_are_the_trees_drives_off_their_lines_tone(name):
    module = PROGRAMS[name]()
    tree = read(module).tree()
    lines, drives = drive_tones(module)
    assert lines == tree[0]
    assert drives == off_line(tree[1])


def test_the_two_programs_of_off_line_drives():
    _, cross_drives = drive_tones(_cross())
    # Line 0 at line 1's tone, then line 1 at line 0's tone in a loop of 5.
    assert [(node[2], node[3], trips, arms) for node, trips, arms in cross_drives] == [
        (0, 1, (), ()),
        (1, 0, (5,), ()),
    ]
    _, ef_drives = drive_tones(_ef_in_arm())
    ((node, trips, arms),) = ef_drives
    assert (node[2], node[3], trips, arms) == (0, -1, (3,), (True,))


def test_a_kept_call_is_read_through_in_the_callers_numbers():
    module = program_tree.kept(program_tree.three_calls(3))
    tree = read(module).tree()
    # Every drive of the three calls plays its own line's tone.
    assert all(node[2] == node[3] for node in through_calls(tree))
    assert drive_tones(module) == (tree[0], [])


def test_a_drive_at_another_lines_tone_through_a_call_names_that_line():
    """The tree gives the drive of ``x`` only as the place of its tone among
    ``x``'s arguments; the call passes line 0 with line 1's tone."""
    text = program_tree.three_calls(3)
    text = text.replace(
        "%a1, %at1 = pulse.call @x(%a, %at)", "%a1, %bt1 = pulse.call @x(%a, %bt)"
    ).replace(
        "iter_args(%l = %a1, %lt = %at1, %m = %b, %mt = %bt)",
        "iter_args(%l = %a1, %lt = %at, %m = %b, %mt = %bt1)",
    )
    module = program_tree.kept(text)
    lines, drives = drive_tones(module)
    assert lines == read(module).tree()[0]
    assert drives == [(("drive", None, 0, 1, 0, 40, [], False), (), ())]


# ── A 1-2 tone shifted onto f01 ────────────────────────────────────────────


@pulse.kernel
def onto_f01(q, shift: float):
    d = get_drive_line(q)
    ef = d.tones[(1, 2)]
    drive(d, gaussian(duration=48, amplitude=0.1096, sigma=12.0))
    shift_frequency(ef, shift)
    drive(d, gaussian(duration=48, amplitude=0.039, sigma=12.0), tone=ef)
    wait(d, 37)
    drive(d, gaussian(duration=48, amplitude=0.039, sigma=12.0), tone=ef)


def test_a_1_2_tone_shifted_onto_f01_is_told_apart_from_the_lines_own_tone():
    compiled = pulse.compile(onto_f01, quantum_system=SYSTEM, schedule="rcp")
    drives = [
        event
        for event in compiled.lower(SYSTEM.qudits[0], 0.0).export_to_controller()["events"]
        if event["kind"] == "drive"
    ]
    f01, f12 = (
        (event["tones"][0] if "tones" in event else event)["frequency_hz"] for event in drives[:2]
    )
    scheduled = compiled.lower(SYSTEM.qudits[0], f01 - f12)
    # The export gives the three drives one frequency.
    frequencies = {
        (event["tones"][0] if "tones" in event else event)["frequency_hz"]
        for event in scheduled.export_to_controller()["events"]
        if event["kind"] == "drive"
    }
    assert len(frequencies) == 1 and frequencies.pop() == pytest.approx(f01)
    lines, found = backends._drive_tones(None, scheduled)
    tree = backends._program_tree(None, scheduled)
    assert lines == tree[0] == [("drive", 0)]
    assert found == off_line(tree[1])
    assert [(node[2], node[3], node[4], trips, arms) for node, trips, arms in found] == [
        (0, -1, 48, (), ()),
        (0, -1, 133, (), ()),
    ]


# ── Every drive on its own line's tone ─────────────────────────────────────


@pulse.kernel
def own_tones(q, count: int):
    d = get_drive_line(q)
    r = get_readout_line(q)
    for _ in range(count):
        drive(d, gaussian(duration=48, amplitude=0.1, sigma=12.0))
        sync(d, r)
        if readout(r, square(200, 0.05)):
            drive(d, gaussian(duration=48, amplitude=0.1, sigma=12.0))
        sync(d, r)


@pytest.mark.parametrize("count", [1, 10, 10_000])
def test_an_empty_list_when_every_drive_plays_its_own_lines_tone(count):
    compiled = pulse.compile(own_tones, quantum_system=SYSTEM)
    scheduled = compiled.lower(SYSTEM.qudits[0], count)
    assert backends._drive_tones(None, scheduled) == ([("drive", 0), ("readout", 0)], [])
    assert off_line(backends._program_tree(None, scheduled)[1]) == []


# ── Coupling lines: through the tree ───────────────────────────────────────


def test_a_program_with_a_coupling_line_is_read_through_the_tree():
    lowered = detune.lower(A, D, 0.31)
    tree = backends._program_tree(Sequencer(), lowered)
    assert backends._drive_tones(Sequencer(), lowered) == (tree[0], off_line(tree[1]))
    with pytest.raises(backends.IncompatibleBackendError, match="does not play coupling lines"):
        backends._drive_tones(Sequencer(coupling_lines=False), lowered)
    # Without one, any backend; read in place.
    lowered = plain.lower(A)
    assert backends._drive_tones(Sequencer(coupling_lines=False), lowered) == (
        read(lowered._module).tree()[0],
        [],
    )


# ── Threads ────────────────────────────────────────────────────────────────


def test_threads_read_the_drives_of_one_program_and_of_new_ones():
    """Threads read one scheduled program and programs of their own at the
    same time; each reading is the one read alone."""
    compiled = pulse.compile(onto_f01, quantum_system=SYSTEM, schedule="rcp")
    shared = compiled.lower(SYSTEM.qudits[0], 2.0e8)
    want = backends._drive_tones(None, shared)
    assert len(want[1]) == 2
    kept_text = program_tree.three_calls(3)
    kept_want = drive_tones(program_tree.kept(kept_text))
    failed: list[BaseException] = []
    start = threading.Barrier(8)

    def work(k: int) -> None:
        try:
            start.wait()
            for step in range(40):
                assert backends._drive_tones(None, shared) == want
                if step % 8 == k % 8:
                    own = compiled.lower(SYSTEM.qudits[0], 2.0e8)
                    assert backends._drive_tones(None, own) == want
                    assert drive_tones(program_tree.kept(kept_text)) == kept_want
        except BaseException as error:  # noqa: BLE001 - reported below
            failed.append(error)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not failed, failed
