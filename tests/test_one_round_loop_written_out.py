# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop of one round whose rounds read a measurement is written out after
scheduling. Its upper bound and its step can be one constant (1), which was
erased twice there: under alap and alap_rcp the compile crashed. The program
is a loop of one round around a kept loop of N rounds that read a measurement
on one line, change the phase of a second line's tone with the answer, and
sync those two lines with a third line's drive.

Each case compiles under every policy, the kept loop gives the events of the
same loop written out, and the passes that leave repeated rounds out give the
events of those that walk every round. The library reads
CUDAQ_PULSE_TEST_WALK_LOOPS once, as it loads: the walked side runs in a
process of its own.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
    wait,
)

assert "CUDAQ_PULSE_TEST_WALK_LOOPS" not in os.environ or __name__ == "__main__"

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
ROUNDS = (2, 3, 4)
QS = pulse.quantum_system("transmon_surface17")


@pulse.classical(max_latency_ns=100)
def correction(bits: pulse.Bits) -> float:
    return 0.3 * bits[0]


def kernel(rounds: int, third: int, unroll_threshold: int):
    @pulse.kernel(unroll_threshold=unroll_threshold)
    def k(q, o, t):
        wait(get_readout_line(q), 1082)
        for _ in range(1):
            for _ in range(rounds):
                d, r, e = get_drive_line(q), get_readout_line(q), get_drive_line(o)
                drive(d, square(1700, 0.01))
                m = readout(r, square(100, 0.05))
                wait(r, 4903)
                shift_phase(e.tone, correction.submit([m]).result())
                drive(e, square(5000, 0.01))
                g = get_drive_line(t)
                drive(g, square(third, 0.01))
                sync(d, e, g)
            wait(get_readout_line(q), 0)
        drive(get_drive_line(q), square(32, 0.01))

    return k


def events(rounds: int, policy: str, unroll_threshold: int = 0) -> list[list]:
    """The scheduled events, sorted: kind, line, start and length."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lowered = pulse.compile(
            kernel(rounds, 5015, unroll_threshold), quantum_system=QS, schedule=policy
        ).lower(QS.qudit("X1"), QS.qudit("D1"), QS.qudit("Z1"))
    return sorted([e.kind, e.line, e.start_cycles, e.duration_cycles] for e in lowered.schedule)


def all_events() -> list[list[list]]:
    return [events(rounds, policy) for rounds in ROUNDS for policy in POLICIES]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("rounds", ROUNDS)
def test_kept_gives_the_events_written_out(rounds, policy):
    kept = events(rounds, policy)
    assert sum(e[0] == "answer" for e in kept) == rounds
    assert kept == events(rounds, policy, unroll_threshold=10**7)


def test_rounds_left_out_give_the_events_walked():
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
    assert all_events() == json.loads(run.stdout)


if __name__ == "__main__":
    print(json.dumps(all_events()))
