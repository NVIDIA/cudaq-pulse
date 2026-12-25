# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""docs/user_guide/calibrations.rst runs, and prints what it says it prints.

The page's Python blocks run in order in one namespace, and each output
block (``.. code-block:: text`` with ``:class: output``) is what the block
before it prints, line for line. The callee the page shows is the one the
native step makes of its ``x``."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

from tests.test_tutorials import _runnable, code_blocks

_PAGE = Path(__file__).resolve().parents[1] / "docs" / "user_guide" / "calibrations.rst"

pytestmark = pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/")


@pytest.fixture(scope="module")
def page():
    """The page's names after its blocks ran, each checked against its output block."""
    namespace: dict = {"__name__": "calibrations_page"}
    checked = 0
    for number, (classes, code, shown) in enumerate(code_blocks(_PAGE), 1):
        if not _runnable(classes):
            continue
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(code, f"{_PAGE.name}, block {number}", "exec"), namespace)
        printed = [line.rstrip() for line in out.getvalue().splitlines()]
        assert printed == (shown or []), f"block {number}: printed {printed!r}, shows {shown!r}"
        checked += shown is not None
    assert checked == 7
    return namespace


def test_the_page_runs_and_prints_what_it_shows(page):
    assert {"device", "system", "mixed", "flipped"} <= page.keys()


def test_the_pages_int_length_is_given_by_each_call_or_left_at_its_default(page):
    import cudaq_pulse as pulse

    wide = page["wide"].gate("x_wide")

    @pulse.kernel
    def shot(q, width: int):
        wide(q, amplitude=0.25, width=width)

    for width in (40, 56):
        program = pulse.compile(shot).lower(page["wide"].qudits[0], width)
        assert [e.duration_cycles for e in program.schedule] == [width]

    @pulse.kernel
    def written(q):
        wide(q, amplitude=0.25)

    program = pulse.compile(written).lower(page["wide"].qudits[0])
    assert [e.duration_cycles for e in program.schedule] == [40]


def test_the_kernel_compiles_the_same_on_the_kernels_and_on_the_texts(page):
    import cudaq_pulse as pulse

    def schedule(system):
        program = pulse.compile(page["flip_and_read"], schedule="asap").lower(system.qudits[0])
        return [(e.kind, e.start_cycles, e.duration_cycles) for e in program.schedule]

    assert schedule(page["device"]) == schedule(page["system"]) == schedule(page["mixed"])


# A module that calls x as another compiler writes it: the page shows the
# function the native step makes of the system's x for such a call.
_SHOT = """module {
  func.func @shot(%q: !pulse.qudit) {
    %amp = arith.constant 0.25 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d1, %t1 = pulse.call @x(%amp, %d, %t)
        : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}"""


def test_the_callee_the_page_shows_is_the_one_made_of_its_x(page):
    from cudaq_pulse._native import _cudaq_pulse_native as native

    resolved = native.resolve_definitions(
        _SHOT.encode(), dict(page["system"].mlir_definitions)
    ).decode()
    shown = re.search(r"func\.func private (@x\.[0-9a-f]{8})\(", _PAGE.read_text())
    assert shown and f"func.func private {shown[1]}(" in resolved
