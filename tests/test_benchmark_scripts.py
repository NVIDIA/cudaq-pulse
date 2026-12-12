# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The benchmark scripts answer ``--help`` and refuse unknown options and low counts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.level1

_REPO_ROOT = Path(__file__).resolve().parent.parent

_UNROLL = "benchmarks/compiler/unroll_threshold.py"
_SURFACE = "benchmarks/compiler/surface_round_stages.py"


@pytest.mark.parametrize(
    "script, expected",
    [
        (_UNROLL, ["--no-sim"]),
        (_SURFACE, ["--repeat-to", "--policy", "--no-control", "--inloop"]),
    ],
)
def test_help_exits_zero_and_names_the_options(script, expected):
    result = subprocess.run(
        [sys.executable, str(_REPO_ROOT / script), "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    for option in expected:
        assert option in result.stdout, f"{option} missing from {script} --help"


@pytest.mark.parametrize("script", [_UNROLL, _SURFACE])
def test_unknown_option_exits_two(script):
    result = subprocess.run(
        [sys.executable, str(_REPO_ROOT / script), "--bogus"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2


@pytest.mark.parametrize(
    ("script", "option", "bad_value"),
    [
        ("benchmarks/compiler/mlir_pipeline_bench.py", "--repeats", "0"),
        ("benchmarks/compiler/mlir_pipeline_bench.py", "--repeats", "-1"),
        ("benchmarks/compiler/relocation_bench.py", "--iterations", "0"),
        ("benchmarks/compiler/specialize_bench.py", "--iterations", "0"),
        ("benchmarks/classical/classical_calls.py", "--repeats", "0"),
        ("benchmarks/classical/classical_calls.py", "--max-calls", "0"),
        ("benchmarks/simulation/qec_scaling.py", "--repeats", "0"),
        ("benchmarks/classical/adaptive_t1_estimates.py", "--trajectories", "0"),
        ("benchmarks/classical/decoder_round_trip.py", "--rounds", "0"),
        ("benchmarks/classical/decoder_round_trip.py", "--warmup", "-1"),
        ("benchmarks/compiler/compile_time.py", "--iterations", "0"),
        ("benchmarks/compiler/controller_export.py", "--repeats", "0"),
        ("benchmarks/compiler/controller_export.py", "--rounds", "0"),
        ("benchmarks/compiler/controller_export.py", "--lines", "0"),
    ],
)
def test_benchmark_script_refuses_invalid_counts(script: str, option: str, bad_value: str) -> None:
    result = subprocess.run(
        [sys.executable, str(_REPO_ROOT / script), option, bad_value],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2, (
        f"{script} {option} {bad_value}: {result.stdout}\n{result.stderr}"
    )
    assert option in result.stderr
    assert "must be at least" in result.stderr
