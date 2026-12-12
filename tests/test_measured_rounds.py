# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A program's measured depth is not limited by Python's recursion limit."""

from __future__ import annotations

import sys

import cudaq_pulse as pulse
import pytest

from tests._handles import Q


@pytest.mark.parametrize("branches", ["all", "sampled"])
def test_more_measured_rounds_than_the_recursion_limit_simulate(branches):
    # The qudit is never driven, so every round has one outcome and the tree
    # is one path as deep as the rounds.
    rounds = sys.getrecursionlimit() + 100
    source = "def kernel(q):\n    line = get_drive_line(q)\n    probe = get_readout_line(q)\n"
    source += "    sync(line, probe)\n    readout(probe, square(16, 0.05))\n" * rounds
    scope = dict(vars(pulse))
    exec(compile(source, f"<{rounds} readouts>", "exec"), scope)
    lowered = pulse.compile(pulse.kernel(scope["kernel"])).lower(Q[0])
    result = pulse.simulate(lowered, levels=2, dt_ns=0.5, shots_count=3, seed=3, branches=branches)
    assert len(result.measurements) == rounds
    assert result.records.shape == (3, rounds)
    assert not result.records.any()


@pulse.classical(max_latency_ns=0)
def _longer(bit: pulse.Bits, wait_cycles: float) -> float:
    return wait_cycles + 8.0 * bit[0]


@pytest.mark.parametrize("branches", ["all", "sampled"])
def test_more_rounds_of_a_measure_and_call_loop_than_the_recursion_limit_simulate(branches):
    # Each round reads out and calls a function whose answer sets the next
    # round's wait, so the one path takes a measurement and a call per round.
    rounds = sys.getrecursionlimit() + 100

    @pulse.kernel
    def kernel(q, wait_cycles: float):
        line = get_drive_line(q)
        probe = get_readout_line(q)
        for _ in range(rounds):
            wait(line, wait_cycles, bounds=(16, 4000))
            sync(line, probe)
            m = readout(probe, square(16, 0.05))
            sync(line, probe)
            wait_cycles = _longer.submit([m], wait_cycles).result()

    lowered = pulse.compile(kernel).lower(Q[0], 16.0)
    result = pulse.simulate(lowered, levels=2, dt_ns=0.5, shots_count=3, seed=3, branches=branches)
    assert len(result.measurements) == rounds
    assert [len(branch.calls) for branch in result.branches] == [rounds]
    assert not result.records.any()
