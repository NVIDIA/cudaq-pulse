# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""docs/user_guide/scheduling.rst runs, and prints what it says it prints.

The page's Python blocks run in order in one namespace, as a tutorial
page's do, and each output block (``.. code-block:: text`` with ``:class:
output``) is what the block before it prints, line for line. A block with
``:class: fragment`` is not run, and one with ``:class: viz`` runs only with
matplotlib. ``asap`` and ``alap`` with no lanes and ``rcp`` and ``alap_rcp``
with two give four different schedules of the page's kernel."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest

from tests.test_tutorials import _runnable, code_blocks

_PAGE = Path(__file__).resolve().parents[1] / "docs" / "user_guide" / "scheduling.rst"

pytestmark = pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/")


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    """The page's names after its blocks ran, each checked against its output block."""
    namespace: dict = {"__name__": "scheduling_page"}
    blocks = code_blocks(_PAGE)
    checked = 0
    with contextlib.chdir(tmp_path_factory.mktemp("scheduling_page")):
        for number, (classes, code, shown) in enumerate(blocks, 1):
            if not _runnable(classes):
                continue
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(code, f"{_PAGE.name}, block {number}", "exec"), namespace)
            printed = [line.rstrip() for line in out.getvalue().splitlines()]
            if shown is None:
                assert printed == [], f"block {number} prints {printed!r} and shows no output"
                continue
            assert printed == shown, (
                f"block {number}: printed {printed!r}, its output block shows {shown!r}"
            )
            checked += 1
    assert checked >= 6
    return namespace


def test_the_page_runs_and_prints_what_it_shows(page):
    assert {"prepare_and_reset", "excite_and_hold", "no_lanes", "two_lanes", "checked"} <= (
        page.keys()
    )


def test_the_four_policies_place_the_page_kernel_differently(page):
    pulse = page["pulse"]

    def placed(control_system):
        programs = [
            pulse.compile(
                page["prepare_and_reset"],
                quantum_system=page["system"],
                control_system=control_system,
                schedule=policy,
            ).lower(*page["arguments"])
            for policy in page["policies"]
        ]
        starts = [tuple((e.kind, e.line, e.start) for e in p.schedule) for p in programs]
        return starts, [p.options.schedule for p in programs]

    assert page["policies"] == ("asap", "alap", "rcp", "alap_rcp")
    free, by = placed(page["no_lanes"])
    assert by[:2] == ["asap", "alap"]
    # Without a controller too the lanes are checked, and asap and alap are placed by them.
    starts, by = placed(page["two_lanes"])
    assert by == ["rcp", "alap_rcp", "rcp", "alap_rcp"]
    assert starts[0] == starts[2] and starts[1] == starts[3] and starts[0] != starts[1]
    assert len({*free[:2], *starts[2:]}) == 4
    # And with a controller.
    starts, by = placed(page["checked"])
    assert by == ["rcp", "alap_rcp", "rcp", "alap_rcp"]
    assert starts[0] == starts[2] and starts[1] == starts[3] and starts[0] != starts[1]
