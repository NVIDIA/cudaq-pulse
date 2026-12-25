# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Rust performance ledger covers the live Python case registry."""

import json
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "tools" / "perf-gate-rust.py"
FIXTURES = ROOT / "rust" / "cudaq-pulse-bench" / "fixtures"
if not CHECKER.is_file():
    pytest.skip("the Rust performance ledger check needs the source tree", allow_module_level=True)


def test_the_python_performance_cases_have_rust_twin_entries():
    assert run_path(str(CHECKER))["main"](["--check-twins"]) == 0


def test_a_new_python_case_without_a_rust_twin_entry_fails(monkeypatch, capsys):
    from benchmarks.perf_gate import cases

    extra = replace(cases.CASES[0], name="injected_python_gate_case")
    monkeypatch.setattr(cases, "CASES", (*cases.CASES, extra))

    assert run_path(str(CHECKER))["main"](["--check-twins"]) == 1
    assert "missing Rust twin entry for injected_python_gate_case" in capsys.readouterr().err


def test_the_rust_lowering_fixtures_match_the_python_performance_gate():
    from cudaq_pulse._target import canonical_bytes, export

    from benchmarks.perf_gate import cases

    names = {"bind_cached", "bind_new_value", "specialize_wait"}
    expected = json.loads((FIXTURES / "lowering.json").read_bytes())
    assert set(expected) == names
    assert (FIXTURES / "target.json").read_bytes() == canonical_bytes(export(cases._DEVICE))
    observed = {}
    for case in cases.CASES:
        if case.name in names:
            assert case.sizes is not None
            observed[case.name] = {"repetitions": case.reps, "sizes": case.sizes(case.setup()(0))}
    assert observed == expected
