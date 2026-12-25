# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measured ifs in the body of a kept loop, over a list of lines.

Each if puts back the lines its arm wrote into the list. At the top of a
trace it records again only the slots written since the last if, unless code
changed the list in between; in a kept loop's body it recorded every slot of
every such list at every if, so a round of a reset per ancilla traced in time
growing as the square of the qudits. Now the body's ifs, too, record every
slot only when code may have changed a container since the last one.
"""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.compiler import DEFAULT_PASSES
from cudaq_pulse.kernel import _branch_journal
from cudaq_pulse.ops import *  # noqa: F403

from tests._handles import ladder_target

SYSTEM = ladder_target(64)
PASSES = [p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES]


@pulse.kernel
def _swap(lines: list):
    # A kernel helper is traced inline, so the loop around it stays kept.
    lines[4], lines[5] = lines[5], lines[4]


# Code run between the first and second ifs of a round, and between the
# second and third: each puts the list back as it was by the round's end.
_BETWEEN = {
    "nothing": ("", ""),
    "swap": ("drives[4], drives[5] = drives[5], drives[4]",) * 2,
    "reverse": ("drives.reverse()",) * 2,
    "rotate": ("drives.append(drives.pop(0))", "drives.insert(0, drives.pop())"),
    "slice": ("drives[4:6] = [drives[5], drives[4]]",) * 2,
    "helper": ("swap(drives)",) * 2,
    "setitem": (
        "drives.__setitem__(4, drives[5]); drives.__setitem__(5, first)",
        "drives.__setitem__(5, drives[4]); drives.__setitem__(4, first)",
    ),
}


def _kernel(between: str, back: str):
    source = f"""
def rounds_of(qs: list[pulse.Qudit], rounds: int):
    drives = [get_drive_line(q) for q in qs]
    reads = [get_readout_line(q) for q in qs[4:]]
    for _ in range(rounds):
        first = drives[4]
        outcomes = [readout(r, square(40, 0.1)) for r in reads]
        if outcomes[0]:
            drive(drives[4], square(16, 0.2))
        {between}
        if outcomes[1]:
            drive(drives[5], square(24, 0.2))
        {back}
        if outcomes[2]:
            drive(drives[4], square(32, 0.2))
        sync(*drives, *reads)
"""
    scope = {"pulse": pulse, "swap": _swap}
    exec("from cudaq_pulse.ops import *\n" + source, scope)
    return pulse.kernel(scope["rounds_of"])


def _events(kernel, unroll: int) -> tuple[bool, list[tuple]]:
    """Whether the rounds of *kernel* stay one loop, and the events."""
    compiled = pulse.compile(kernel, quantum_system=SYSTEM, unroll_threshold=unroll, passes=PASSES)
    lowered = compiled.lower([SYSTEM.qudits[i] for i in range(8)], 3)
    events = sorted((e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in lowered.schedule)
    return "scf.for" in lowered.mlir(), events


@pytest.mark.parametrize("name", sorted(_BETWEEN))
def test_a_kept_body_puts_its_lines_back_as_written_out(name):
    # The rounds kept as one body play what they play written out, where
    # code between the ifs moves the lines of the list and puts them back.
    kernel = _kernel(*_BETWEEN[name])
    kept, events = _events(kernel, 0)
    assert kept
    assert events == _events(kernel, 10**6)[1]


@pulse.kernel
def _resets(qs: list[pulse.Qudit], rounds: int):
    drives = [get_drive_line(q) for q in qs]  # noqa: F405
    reads = [get_readout_line(q) for q in qs[32:]]  # noqa: F405
    for _ in range(rounds):
        sync(*drives, *reads)  # noqa: F405
        outcomes = [readout(r, square(40, 0.1)) for r in reads]  # noqa: F405
        sync(*drives, *reads)  # noqa: F405
        for a in range(len(reads)):
            if outcomes[a]:
                drive(drives[32 + a], square(16, 0.2))  # noqa: F405


def test_a_kept_body_records_each_list_whole_once(monkeypatch):
    # 32 ifs in the body, over a list of 64 lines and one of 32: each list
    # is recorded whole at the body's first if, and then only its slots
    # written are, whatever the ifs.
    whole: list[int] = []
    recorded = _branch_journal._canonical_list

    def counted(emitter, obj, full):
        if full:
            whole.append(len(obj))
        return recorded(emitter, obj, full)

    monkeypatch.setattr(_branch_journal, "_canonical_list", counted)
    qs = [SYSTEM.qudits[i] for i in range(64)]
    lowered = pulse.compile(_resets, quantum_system=SYSTEM).lower(qs, 10)
    assert sorted(whole) == [32, 64]
    written_out = pulse.compile(
        _resets, quantum_system=SYSTEM, unroll_threshold=10**6, passes=PASSES
    ).lower(qs, 10)
    kept = pulse.compile(_resets, quantum_system=SYSTEM, passes=PASSES).lower(qs, 10)

    def events(lowered):
        return sorted(
            (e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in lowered.schedule
        )

    assert events(kept) == events(written_out)
    assert len(lowered.schedule) == len(kept.schedule)
