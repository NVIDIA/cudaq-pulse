# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Rust performance ledger covers the live Python case registry."""

from dataclasses import replace
from pathlib import Path
from runpy import run_path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "tools" / "perf-gate-rust.py"
if not CHECKER.is_file():
    pytest.skip("the Rust performance ledger check needs the source tree", allow_module_level=True)

pytestmark = pytest.mark.level0


def test_the_python_performance_cases_have_rust_twin_entries():
    assert run_path(str(CHECKER))["main"](["--check-twins"]) == 0


def test_a_new_python_case_without_a_rust_twin_entry_fails(monkeypatch, capsys):
    from benchmarks.perf_gate import cases

    extra = replace(cases.CASES[0], name="injected_python_gate_case")
    monkeypatch.setattr(cases, "CASES", (*cases.CASES, extra))

    assert run_path(str(CHECKER))["main"](["--check-twins"]) == 1
    assert "missing Rust twin entry for injected_python_gate_case" in capsys.readouterr().err
