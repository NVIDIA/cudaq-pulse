# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""docs/user_guide/control_systems.rst runs, and prints what it says it prints.

The page's Python blocks run in order in one namespace, and each output block
(``.. code-block:: text`` with ``:class: output``) is what the block before it
prints, line for line. A block with ``:class: fragment`` is not run. The page's
worked ``active_reset`` kernel is lowered and checked for the feedback latency
the page describes."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest

from tests.test_tutorials import _runnable, code_blocks

_PAGE = Path(__file__).resolve().parents[1] / "docs" / "user_guide" / "control_systems.rst"

pytestmark = pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/")


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    """The page's names after its blocks ran, each checked against its output block."""
    namespace: dict = {"__name__": "control_systems_page"}
    ran = 0
    checked = 0
    with contextlib.chdir(tmp_path_factory.mktemp("control_systems_page")):
        for number, (classes, code, shown) in enumerate(code_blocks(_PAGE), 1):
            if not _runnable(classes):
                continue
            out = io.StringIO()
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
    assert ran == 7
    assert checked == 2
    return namespace


def test_the_page_runs_and_prints_what_it_shows(page):
    assert {"box", "control_system", "system", "active_reset", "scheduled", "links", "limits"} <= (
        page.keys()
    )


def test_every_kernel_of_the_page_lowers_with_feedback_latency(page):
    pulse = page["pulse"]
    kernels = {name for name, value in page.items() if isinstance(value, pulse.Kernel)}
    assert kernels == {"active_reset"}

    program = page["active_reset"].lower(
        page["system"].qudits[0],
        flip_duration=40 * pulse.ns,
        flip_sigma=10 * pulse.ns,
        flip_amplitude=0.5,
        readout_duration=200 * pulse.ns,
    )
    assert program.duration == 480 * pulse.ns
    assert [
        (e.kind, e.line, e.start_cycles, e.start_cycles + e.duration_cycles)
        for e in program.schedule
    ] == [
        ("drive", 0, 0, 40),
        ("readout", 1, 40, 240),
        ("drive", 0, 440, 480),
    ]
