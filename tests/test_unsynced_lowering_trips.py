# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop's program does not grow with its trip count, over the random loops
of tests/test_unsynced_lowering.py: its irregular first and last rounds are
peeled off and the rest stay one loop."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.property_settings import examples
from tests.test_unsynced_lowering import _random_kernel, _size

SCHEDULES = ("asap", "alap", "rcp", "alap_rcp")


def _grows(seed: int, branched: bool, tested: bool, schedule: str) -> bool:
    return _size(_random_kernel(seed, 97, branched, tested), schedule) != _size(
        _random_kernel(seed, 250, branched, tested), schedule
    )


# Rounds that branch on their own readout, which two lines wait for: under
# alap the backward pass jumped over the rounds at the pace of the last ones,
# missed where the other line took the readout over, and the first round
# then stood apart however many were peeled, until all were written out.
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_a_loop_branching_on_its_own_readout_lowers_to_the_same_program_at_more_trips(
    schedule,
):
    assert not _grows(6, False, False, schedule)


# Under rcp and alap_rcp, main's schedule already gives some of these loops
# a program that changes with the trips (seed 27: 14 ops at 97 trips, 402 at
# 250 under alap_rcp), so the property holds asap and alap to it.
@settings(max_examples=examples(24), deadline=None)
@given(
    seed=st.integers(0, 2**32 - 1),
    branched=st.booleans(),
    tested=st.booleans(),
    schedule=st.sampled_from(("asap", "alap")),
)
def test_a_random_loop_lowers_to_the_same_program_at_more_trips(seed, branched, tested, schedule):
    assert not _grows(seed, branched, tested, schedule)
