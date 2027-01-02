# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scheduling a drifting kept loop that holds a schedule block takes the same
time at any number of rounds."""

import time

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, wait

from tests._tools import skip_raw_limit

qs = pulse.quantum_system("transmon_surface17")
a, b = qs.qudit("D1"), qs.qudit("X1")


@pulse.kernel(schedule="alap")
def echo_block(line):
    drive(line, square(8 * pulse.ns, 0.4))
    wait(line, 4 * pulse.ns)


def _seconds(rounds, schedule):
    best = float("inf")
    for _ in range(7):
        # A new kernel each time: a second compile of the same one is cached.
        @pulse.kernel
        def loop(a, b):
            da, rb = get_drive_line(a), get_readout_line(b)
            for _ in range(rounds):
                readout(rb, square(150 * pulse.ns, 0.05))
                echo_block(da)

        start = time.perf_counter()
        pulse.compile(loop, schedule=schedule, unroll_threshold=0).lower(a, b).mlir()
        best = min(best, time.perf_counter() - start)
    return best


@pytest.mark.level2
@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_scheduling_time_does_not_grow_with_the_rounds(schedule):
    skip_raw_limit("the ratio of two wall-clock times")
    _seconds(10, schedule)  # warm up
    assert _seconds(9990, schedule) < 1.5 * _seconds(1250, schedule)
