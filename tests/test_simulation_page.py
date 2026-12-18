# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The section "Maps of a program" of docs/simulation/index.rst runs and prints
what it shows.

The section's Python blocks run in order in one namespace, as a reader who
pastes them would run them, and each output block is what the block before
it prints, line for line, as on a tutorial page. Its map is then held to
what the section says of it: ``error`` is the average gate fidelity of the
Pauli errors and the leakage, the composed map is the map of the kernel that
drives both pulses, and the map of one transmon at three levels is built
from nine states, which the CPU backend runs together in one simulation.
The page's other blocks are not run here.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np
import pytest

from tests.test_tutorials import code_block_lines, code_blocks

_PAGE = Path(__file__).resolve().parents[1] / "docs" / "simulation" / "index.rst"
_TITLE = "Maps of a program"

pytestmark = pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/")


def _section() -> range:
    """The lines (from 1) of the section: from its title to the line before
    the next title underlined as its own is."""
    lines = _PAGE.read_text(encoding="utf-8").splitlines()
    title = lines.index(_TITLE)
    rule = lines[title + 1][0]
    end = next(
        (
            n
            for n in range(title + 2, len(lines))
            if lines[n] and set(lines[n]) == {rule} and lines[n - 1].strip()
        ),
        len(lines),
    )
    return range(title + 1, end)


@pytest.fixture(scope="module")
def section(tmp_path_factory):
    """The section's names after its blocks ran, each checked against its output block."""
    lines = _section()
    blocks = [
        block
        for block, line in zip(code_blocks(_PAGE), code_block_lines(_PAGE), strict=True)
        if line in lines
    ]
    namespace: dict = {"__name__": "simulation_page"}
    checked = 0
    with contextlib.chdir(tmp_path_factory.mktemp("simulation_page")):
        for number, (_, code, shown) in enumerate(blocks, 1):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(
                    compile(code, f"{_TITLE}, block {number}", "exec", dont_inherit=True), namespace
                )
            printed = [line.rstrip() for line in out.getvalue().splitlines()]
            assert printed == shown, (
                f"block {number}: printed {printed!r}, its output block shows {shown!r}"
            )
            checked += 1
    assert checked >= 4
    return namespace


def test_the_section_runs_and_prints_what_it_shows(section):
    assert {"x_gate", "x_map", "two_x", "composed", "whole"} <= section.keys()


def test_the_error_is_the_fidelity_of_the_pauli_errors_and_the_leakage(section):
    pulse, x_map = section["pulse"], section["x_map"]
    leakage = x_map.leakage()
    process = 1 - leakage - sum(x_map.pauli_error(pulse.gates.X).values())
    d = 2
    assert x_map.error(pulse.gates.X) == pytest.approx(
        1 - (d * process + 1 - leakage) / (d + 1), abs=1e-12
    )


def test_the_composed_map_is_the_map_of_both_pulses(section):
    composed, whole = section["composed"], section["whole"]
    # Two default runs, each within 1e-8 of a finer step.
    assert np.abs(composed.superoperator - whole.superoperator).max() < 1e-8


def test_the_map_of_one_transmon_at_three_levels_runs_nine_states_in_one_simulation(
    section, monkeypatch
):
    import cudaq_pulse.runtime.simulate as simulation

    states = []
    simulate = simulation.simulate

    def counted(*args, **kwargs):
        start = kwargs.get("initial_state")
        states.append(len(start.states) if isinstance(start, simulation._Batch) else 1)
        return simulate(*args, **kwargs)

    monkeypatch.setattr(simulation, "simulate", counted)
    x_map = section["pulse"].simulate_map(section["x_gate"], section["qubit"])
    assert x_map.levels == (3,)
    assert states == [9] and x_map.levels[0] ** 2 == 9
