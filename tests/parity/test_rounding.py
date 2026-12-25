# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Python oracle for the cycle conversion table used by the Rust frontend."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest
from cudaq_pulse import CompilationError, InvalidValueError, Time
from cudaq_pulse._clocks import round_on_grid
from cudaq_pulse._units import in_cycles
from cudaq_pulse.kernel._durations import in_program_cycles

_CASES = json.loads(Path(__file__).with_name("rounding.json").read_text(encoding="utf-8"))
pytestmark = pytest.mark.level0


def _time(nanoseconds):
    if isinstance(nanoseconds, list):
        numerator, denominator = map(int, nanoseconds)
        return Time(Fraction(numerator, denominator))
    return Time(nanoseconds)


@pytest.mark.parametrize("case", _CASES["exact"], ids=lambda case: case["name"])
def test_exact_duration_cycles(case):
    attributes = {"duration": _time(case["nanoseconds"])}
    if "cycles" in case:
        in_program_cycles("wait", attributes, case["clock_ghz"])
        assert attributes["duration"] == int(case["cycles"])
        return
    reason = {
        "fractional": "durations are whole cycles",
        "negative": "a wait cannot be negative",
        "overflow": "a duration is at most 2**53 cycles",
    }[case["error"]]
    with pytest.raises(CompilationError) as rejected:
        in_program_cycles("wait", attributes, case["clock_ghz"])
    assert rejected.value.code == "invalid_duration"
    assert reason in str(rejected.value)


@pytest.mark.parametrize("case", _CASES["rounded"], ids=lambda case: case["name"])
def test_round_duration_cycles(case):
    numerator, denominator = in_cycles(_time(case["nanoseconds"]), case["clock_ghz"])
    if "cycles" in case:
        assert round_on_grid(numerator / denominator, case["grid"], case["direction"]) == int(
            case["cycles"]
        )
    elif case["error"] == "negative":
        with pytest.raises(InvalidValueError, match="finite, non-negative number of cycles"):
            round_on_grid(numerator / denominator, case["grid"], case["direction"])
    else:
        assert case["error"] == "overflow"
        with pytest.raises(OverflowError):
            numerator / denominator
