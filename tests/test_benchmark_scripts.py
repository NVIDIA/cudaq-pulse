# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The benchmark scripts answer ``--help`` and refuse unknown options and low counts."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.level1,
    # A wheel's copy of the tests has only the benchmarks other tests read.
    pytest.mark.skipif(
        not (
            Path(__file__).resolve().parent.parent / "benchmarks" / "compiler" / "wait_sweep.py"
        ).is_file(),
        reason="needs the source tree's benchmarks/",
    ),
]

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
        ("benchmarks/simulation/sweep_batching.py", "--repeats", "0"),
        ("benchmarks/simulation/sweep_batching.py", "--members", "0"),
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


_HELP_SCRIPTS = [
    "benchmarks/classical/adaptive_t1_estimates.py",
    "benchmarks/classical/calibration_protocol.py",
    "benchmarks/classical/classical_calls.py",
    "benchmarks/classical/decoder_round_trip.py",
    "benchmarks/compiler/compile_time.py",
    "benchmarks/compiler/controller_export.py",
    "benchmarks/compiler/mlir_pipeline_bench.py",
    "benchmarks/compiler/relocation_bench.py",
    "benchmarks/compiler/specialize_bench.py",
    "benchmarks/compiler/wait_sweep.py",
    "benchmarks/simulation/qec_scaling.py",
    "benchmarks/simulation/sweep_batching.py",
]


def _option_entries(help_text: str) -> list[list[str]]:
    """The lines of each option entry in argparse help, wrapped lines included."""
    entries: list[list[str]] = []
    current: list[str] | None = None
    for line in help_text.splitlines():
        if re.match(r" {2}-", line):
            current = [line.strip()]
            entries.append(current)
        elif re.match(r" {3,}\S", line) and current is not None:
            current.append(line.strip())
        else:
            current = None
    return entries


def _split_entry(lines: list[str]) -> tuple[str, str]:
    """Split an entry into its flags ("--att ATT") and its help text."""
    first = re.split(r"\s{2,}", lines[0], maxsplit=1)
    return first[0], " ".join(first[1:] + lines[1:]).strip()


@pytest.mark.parametrize("script", _HELP_SCRIPTS)
def test_benchmark_help_describes_every_option_and_default(script: str) -> None:
    result = subprocess.run(
        [sys.executable, str(_REPO_ROOT / script), "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr

    usage = result.stdout.split("\n\n", 1)[0]
    usage_flags = re.findall(r"(?<![\w-])(--?[A-Za-z][\w-]*)", usage)
    in_usage = set(usage_flags) - {"-h", "--help"}
    listed = [_split_entry(entry) for entry in _option_entries(result.stdout)]

    problems = []
    for option in sorted(in_usage):
        text = next((t for f, t in listed if option in re.split(r"[,\s]+", f)), None)
        if text is None:
            problems.append(f"{option} is in the usage but not in the option list")
        elif not text:
            problems.append(f"{option} has no help line")
        elif "(default:" not in text:
            problems.append(f"{option} does not show its default")
    assert not problems, f"{script} --help: " + "; ".join(problems)


# benchmarks/simulation/simulate_scaling.py: the script runs at its smallest
# sizes, prints one table per sweep, and its ``--json`` report describes every
# row of them.

_SCRIPT = _REPO_ROOT / "benchmarks" / "simulation" / "simulate_scaling.py"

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


# The script checks each sweep against a loop of separate simulations.


@pytest.mark.parametrize("register", ["2q-wait", "2q-expect"])
def test_the_sweep_benchmark_matches_the_loop(register: str) -> None:
    script = _REPO_ROOT / "benchmarks" / "simulation" / "sweep_batching.py"
    options = ("--registers", register, "--members", "3", "--repeats", "1", "--json")
    done = subprocess.run(
        [sys.executable, str(script), *options],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    (row,) = json.loads(done.stdout)
    assert (row["register"], row["dimension"], row["members"]) == (register, 9, 3)
