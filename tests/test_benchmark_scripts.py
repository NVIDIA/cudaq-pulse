# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""benchmarks/simulation/simulate_scaling.py: the script runs at its smallest
sizes, prints one table per sweep, and its ``--json`` report describes every
row of them."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "simulation" / "simulate_scaling.py"
if not _SCRIPT.exists():
    pytest.skip("needs the source tree's benchmarks/", allow_module_level=True)

#: The smallest sizes of every sweep: one qudit, two levels, two rounds, one
#: shot, so that the script runs in well under a second.
_SMALLEST = (
    "--repeats",
    "1",
    "--qudits",
    "1",
    "--levels",
    "2",
    "--rounds",
    "2",
    "--shots",
    "1",
)

_SWEEPS = ("qudits", "levels", "rounds", "shots")


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_the_report_describes_every_sweep() -> None:
    done = _run(*_SMALLEST, "--json")
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)

    assert report["system"] == "transmon_lattice:3"
    assert set(report["sweeps"]) == set(_SWEEPS)
    for name in _SWEEPS:
        rows = report["sweeps"][name]
        assert rows, f"the {name} sweep has no row"
        for row in rows:
            assert row["time_ms"] > 0.0, f"the {name} sweep timed no simulation"
            assert row["t_end_ns"] > 0.0
            assert row["dt_ns"] == report["dt_ns"]


def test_each_sweep_varies_one_size_and_holds_the_rest() -> None:
    done = _run(
        "--repeats",
        "1",
        "--qudits",
        "1",
        "2",
        "--levels",
        "2",
        "3",
        "--rounds",
        "2",
        "4",
        "--json",
    )
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)["sweeps"]

    for name in _SWEEPS:
        held = {field: {row[field] for row in report[name]} for field in _SWEEPS}
        varying = {field for field, values in held.items() if len(values) > 1}
        assert varying == {name}, f"the {name} sweep varies {sorted(varying)}"


def test_the_tables_print_without_json() -> None:
    done = _run(*_SMALLEST)
    assert done.returncode == 0, done.stderr
    assert "Time (ms)" in done.stdout
    assert done.stdout.count("Time (ms)") == len(_SWEEPS)


@pytest.mark.parametrize(
    "option, value",
    [("--qudits", "4"), ("--levels", "1"), ("--rounds", "0"), ("--shots", "0"), ("--repeats", "0")],
)
def test_a_size_the_sweeps_cannot_measure_is_refused(option: str, value: str) -> None:
    done = _run(option, value)
    assert done.returncode == 2
    assert option in done.stderr
