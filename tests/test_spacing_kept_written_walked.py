# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loops that hold waits of run-time length, on a controller that issues
two operations of a line exactly ``instruction_cycles`` apart or at least
``instruction_cycles + min_idle_cycles`` apart, give the same verdict kept
rolled as written out, and the same schedule, or the same refusal, whether
the schedule passes leave rounds out or walk every one of them.

With CUDAQ_PULSE_TEST_WALK_LOOPS set as the library loads, the passes walk
every round of a kept loop; the walked side runs in a process of its own.
The drives that end one round and start the next differ in amplitude, so
that no two of them fuse into one drive when the rounds are written out.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.controller import ControllerLimitError
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync, wait

from tests.test_spacing_across_run_time_waits import SPACED, _system, gap, gap_when_it_comes

# The library reads CUDAQ_PULSE_TEST_WALK_LOOPS once, as it loads: set as
# this process started, both sides would walk. Only the child of `walked`
# sets it.
assert "CUDAQ_PULSE_TEST_WALK_LOOPS" not in os.environ or __name__ == "__main__"

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# Rounds (more than a check walks one by one, 64, among them), the wait's
# bounds, whether each round takes an answer and waits it or one answer is
# waited before the loop, an answer taken when it comes or not, and one
# controller or two (the second's line held by a sync each round).
CASES = [
    list(case)
    for case in itertools.product(
        (3, 70), (16, 32), (64, None), ("each", "before"), (False, True), (1, 2)
    )
]


def _held(rounds, lowest, highest, where, blocking, unroll_threshold):
    answer = gap_when_it_comes if blocking else gap
    bounds = (lowest, highest)

    @pulse.kernel(unroll_threshold=unroll_threshold)
    def held(a, b):
        d, r, e = get_drive_line(a), get_readout_line(a), get_drive_line(b)
        outcome = readout(r, square(40, 0.05))
        length = answer.submit([outcome]).result()
        sync(d, r)
        drive(d, square(8, 0.1))
        if where == "before":
            wait(d, length, bounds=bounds)
        for _ in range(rounds):
            if where == "each":
                outcome = readout(r, square(40, 0.05))
                length = answer.submit([outcome]).result()
                sync(d, r)
                wait(d, length, bounds=bounds)
            drive(d, square(8, 0.2))
            sync(d, e)
            drive(e, square(8, 0.1))
            wait(d, 16)

    return held


def outcome(case: list, policy: str, unroll_threshold: int) -> str | list:
    """The refusal of *case* under *policy*, or each controller's events."""
    *program, controllers = case
    qpu = _system(controllers, **SPACED)
    kernel = _held(*program, unroll_threshold)
    try:
        lowered = pulse.compile(kernel, quantum_system=qpu, schedule=policy).lower(*qpu.qudits[:2])
    except ControllerLimitError as refused:
        return " ".join(str(refused).split())
    return [
        [
            [event["kind"], event["line"], event["start_cycles"], event["duration_cycles"]]
            for event in lowered.export_to_controller(controller=c)["events"]
        ]
        for c in range(controllers)
    ]


def outcomes() -> list:
    """Kept and written out, every case under every policy."""
    return [
        [outcome(case, policy, 0), outcome(case, policy, 10**6)]
        for case in CASES
        for policy in POLICIES
    ]


def walked() -> list:
    """outcomes() in a process whose passes walk every round."""
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, __file__],
        env=dict(os.environ, PYTHONPATH=path, CUDAQ_PULSE_TEST_WALK_LOOPS="1"),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
        cwd=Path(__file__).parent.parent,
    )
    return json.loads(run.stdout)


def _verdict(result: str | list) -> str:
    return result if isinstance(result, str) else "compiles"


def test_kept_and_written_out_agree_and_walking_changes_nothing():
    skipped = json.loads(json.dumps(outcomes()))
    names = [(tuple(case), policy) for case in CASES for policy in POLICIES]
    differ = [
        name
        for name, (kept, written) in zip(names, skipped, strict=True)
        if _verdict(kept) != _verdict(written)
    ]
    assert not differ, f"{len(differ)} of {len(names)} differ kept and written out: {differ[:10]}"
    verdicts = [_verdict(kept) for kept, _ in skipped]
    # Both kinds: refused for a length within the bounds, and compiled.
    assert sum("when the wait" in v and "between them lasts" in v for v in verdicts) >= 16
    assert verdicts.count("compiles") >= 100
    walk = walked()
    differ = [name for name, one, other in zip(names, skipped, walk, strict=True) if one != other]
    assert not differ, f"{len(differ)} of {len(names)} differ skipped and walked: {differ[:10]}"


if __name__ == "__main__":
    print(json.dumps(outcomes()))
