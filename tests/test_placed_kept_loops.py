# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kept loop of a kernel over runtime qudits, on several controllers.

The qudits of a call (``qs: list[pulse.Qudit]``) decide which controller
plays each line, so the compile checks each call when it binds them. The
compile did walk the module first, every iteration of every loop, and then
dropped what it found: lowering 1000 rounds of a surface-code round on 241
qudits took 1.5 GB. Now it does not walk, and a kept loop costs the same at
any number of rounds.

The schedule of a kept loop is listed once its events pass 10,000, as a
sequence that builds each event when it is read: it reads as the list of
every event does, in kept loops nested, of a stated period, left with
``break``, and with a measured reset in each round.
"""

from __future__ import annotations

import os
import subprocess
import sys

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import compiler
from cudaq_pulse.controller import DriveLine, ReadoutLine

from tests import _child
from tests._handles import ladder_target

N = 8


def _two_controllers() -> pulse.ControlSystem:
    """Qudits 0-3 on one controller and 4-7 on another, a drive and a
    readout line each, with feedback and peer latencies."""
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(q) for q in qs],
                readout_lines=[ReadoutLine(q) for q in qs],
                feedback_latency_cycles=40,
                peer_latency_cycles=60,
            )
            for qs in (range(0, 4), range(4, 8))
        ],
        reference_clock_ghz=0.01,
    )


SYSTEM = ladder_target(N).replace(control_system=_two_controllers())
QS = [SYSTEM.qudits[i] for i in range(N)]


@pulse.kernel
def resets(qs: list[pulse.Qudit], rounds: int):
    drives = [get_drive_line(q) for q in qs]  # noqa: F821
    reads = [get_readout_line(q) for q in qs[4:]]  # noqa: F821
    for _ in range(rounds):
        for d in drives:
            drive(d, square(16, 0.1))  # noqa: F821
        sync(*drives, *reads)  # noqa: F821
        outcomes = [readout(r, square(40, 0.1)) for r in reads]  # noqa: F821
        sync(*drives, *reads)  # noqa: F821
        for a in range(len(reads)):
            if outcomes[a]:
                drive(drives[4 + a], square(16, 0.2))  # noqa: F821


@pulse.kernel
def nested(qs: list[pulse.Qudit], rounds: int):
    drives = [get_drive_line(q) for q in qs]  # noqa: F821
    r = get_readout_line(qs[7])  # noqa: F821
    for _ in range(rounds):
        for _ in range(12):
            drive(drives[0], square(8, 0.1))  # noqa: F821
            drive(drives[5], square(12, 0.1))  # noqa: F821
        sync(drives[0], drives[5], r)  # noqa: F821
        if readout(r, square(40, 0.1)):  # noqa: F821
            drive(drives[7], square(16, 0.2))  # noqa: F821
        sync(*drives, r)  # noqa: F821


@pulse.kernel
def stated(qs: list[pulse.Qudit], rounds: int):
    drives = [get_drive_line(q) for q in qs]  # noqa: F821
    r = get_readout_line(qs[6])  # noqa: F821
    for _ in range(rounds):
        pulse.round_period(400)
        drive(drives[1], square(16, 0.1))  # noqa: F821
        drive(drives[6], square(24, 0.1))  # noqa: F821
        sync(drives[6], r)  # noqa: F821
        if readout(r, square(40, 0.1)):  # noqa: F821
            drive(drives[6], square(16, 0.2))  # noqa: F821


@pulse.kernel(loop_exit="run_out")
def until_zero(qs: list[pulse.Qudit], rounds: int):
    drives = [get_drive_line(q) for q in qs]  # noqa: F821
    r = get_readout_line(qs[5])  # noqa: F821
    for _ in range(rounds):
        drive(drives[2], square(16, 0.1))  # noqa: F821
        m = readout(r, square(40, 0.1))  # noqa: F821
        sync(drives[5], r)  # noqa: F821
        if not m:
            break
        drive(drives[5], square(16, 0.2))  # noqa: F821
        sync(*drives, r)  # noqa: F821


KERNELS = {"resets": resets, "nested": nested, "stated": stated, "until_zero": until_zero}


def _schedule(kernel, rounds: int, listed: int, monkeypatch) -> pulse.ScheduledKernel:
    """*kernel*'s schedule of *rounds* rounds on QS, listed whole up to
    *listed* events."""
    monkeypatch.setattr(compiler, "_LISTED_EVENTS", listed)
    return pulse.compile(kernel, quantum_system=SYSTEM).lower(QS, rounds).schedule


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_a_kept_loop_built_when_read_reads_as_the_list(name, monkeypatch):
    kernel = KERNELS[name]
    eager = _schedule(kernel, 60, 10**9, monkeypatch)
    lazy = _schedule(kernel, 60, 0, monkeypatch)
    assert type(eager) is list
    assert type(lazy) is not list
    assert len(lazy) == len(eager) > 60
    assert list(lazy) == eager
    assert [lazy[i] for i in range(len(eager))] == eager
    assert lazy[-1] == eager[-1]
    assert list(lazy[7:-5:3]) == eager[7:-5:3]


@pytest.mark.parametrize("name", ["nested", "resets"])
def test_the_rounds_kept_are_the_rounds_written_out(name, monkeypatch):
    # The same loop of 9 rounds kept and written out, its pulses not fused:
    # the same events. (A stated period and a break need a kept loop.)
    from cudaq_pulse.compiler import DEFAULT_PASSES

    monkeypatch.setattr(compiler, "_LISTED_EVENTS", 0)
    passes = [p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES]

    def events(unroll: int):
        compiled = pulse.compile(
            KERNELS[name], quantum_system=SYSTEM, unroll_threshold=unroll, passes=passes
        )
        schedule = compiled.lower(QS, 9).schedule
        return sorted((e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in schedule)

    assert events(0) == events(10**6)


_CHILD = """
import json, time
import cudaq_pulse as pulse
from tests.test_placed_kept_loops import QS, SYSTEM, resets
t = time.perf_counter()
lowered = pulse.compile(resets, quantum_system=SYSTEM).lower(QS, ROUNDS)
print(json.dumps({"s": time.perf_counter() - t, "events": len(lowered.schedule),
                  "ns": float(lowered.duration)}))
"""


@pytest.mark.level1
def test_a_million_kept_rounds_lower_as_a_few():
    # A walk of every round would play 16 million events: minutes and GB.
    code = _child.limits(30, 600) + _CHILD.replace("ROUNDS", str(10**6))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([root, *(p for p in sys.path if p)]))
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=root, env=env, check=False
    )
    assert out.returncode == 0, out.stderr[-2000:]
    import json

    found = json.loads(out.stdout.strip().splitlines()[-1])
    one = pulse.compile(resets, quantum_system=SYSTEM).lower(QS, 1)
    assert found["events"] == 10**6 * len(one.schedule)
    assert found["ns"] == 10**6 * float(one.duration)
