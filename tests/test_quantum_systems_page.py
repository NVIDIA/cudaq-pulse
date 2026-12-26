# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""docs/user_guide/quantum_systems.rst runs, and prints what it says it prints.

The page's Python blocks run in order in one namespace inside a temporary
directory containing ``chip.json`` (written from ``transmon_surface17`` with
``layout=[4, 5, 6]`` so block 1's ``QuantumSystem.load("chip.json")`` works).
Block 1's deliberate mutation line is asserted to raise ``ValueError`` with the
message its comment quotes, and the output block is compared line for line."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path

import pytest

from tests.test_tutorials import _runnable, code_blocks

_PAGE = Path(__file__).resolve().parents[1] / "docs" / "user_guide" / "quantum_systems.rst"

pytestmark = pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/")


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    """The page's names after its blocks ran, each checked against its output block."""
    import cudaq_pulse as pulse

    workdir = tmp_path_factory.mktemp("quantum_systems_page")
    chip = pulse.quantum_system("transmon_surface17", layout=[4, 5, 6])
    (workdir / "chip.json").write_text(json.dumps(chip.as_dict()), encoding="utf-8")

    namespace: dict = {"__name__": "quantum_systems_page"}
    ran = 0
    checked = 0
    with contextlib.chdir(workdir):
        for number, (classes, code, shown) in enumerate(code_blocks(_PAGE), 1):
            if not _runnable(classes):
                continue
            out = io.StringIO()
            if number == 1:
                lines = code.splitlines()
                assert "ValueError: assignment destination is read-only" in lines[-1]
                body = "\n".join(lines[:-1])
                with contextlib.redirect_stdout(out):
                    exec(
                        compile(body, f"{_PAGE.name}, block {number}", "exec", dont_inherit=True),
                        namespace,
                    )
                with pytest.raises(ValueError, match="assignment destination is read-only"):
                    exec(
                        compile(
                            lines[-1], f"{_PAGE.name}, block {number}", "exec", dont_inherit=True
                        ),
                        namespace,
                    )
            else:
                with contextlib.redirect_stdout(out):
                    exec(
                        compile(code, f"{_PAGE.name}, block {number}", "exec", dont_inherit=True),
                        namespace,
                    )
            printed = [line.rstrip() for line in out.getvalue().splitlines()]
            assert printed == (shown or []), (
                f"block {number}: printed {printed!r}, its output block shows {shown!r}"
            )
            ran += 1
            if shown is not None:
                checked += 1
    assert ran == 13
    assert checked == 1
    return namespace


def test_the_page_runs_and_prints_what_it_shows(page):
    assert {"qs", "chip", "qpu", "detuned", "first_two", "x_then_measure", "cal"} <= page.keys()
    assert page["chip"].layout == (4, 5, 6)
    assert page["qpu"].name == "pair"
    assert (
        page["detuned"].physical_qudits[0].frequency_hz
        != page["first_two"].physical_qudits[0].frequency_hz
    )


def test_page_comments_match_values(page):
    cal = page["cal"]
    assert cal.entry("qudits", "D4", "ec") is not None
    assert math.isfinite(cal.exchange_hz("X2-D4"))
