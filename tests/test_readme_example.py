# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The README's quick example and the getting-started Hello World run.

Both run as a reader would run them, in a fresh namespace. The README's
example is the Hello World kernel: it prints the schedule that the README
and Getting Started both show, then the outcome of one simulated shot, a
level of its transmon. The Hello World of Getting Started
prints the schedule and the sweep its output blocks show, and the
simulation page, which defines the same kernel, the P(1), the shots count
and the sweeps of its own.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
from pathlib import Path

import cudaq_pulse as pulse
import pytest

from tests.test_tutorials import code_blocks

_ROOT = Path(__file__).resolve().parents[1]
_README = _ROOT / "README.md"
_GETTING_STARTED = _ROOT / "docs" / "getting_started.rst"
_SIMULATION = _ROOT / "docs" / "simulation" / "index.rst"
_BUILD_BIN = _ROOT / "build" / "dev" / "bin"
_PYTHON_FENCE = re.compile(r"```python\n(.*?)\n```", re.S)
_TEXT_FENCE = re.compile(r"```text\n(.*?)\n```", re.S)


@pytest.fixture(autouse=True)
def _cudaq_pulse_opt_on_path(monkeypatch):
    """A build tree stages cudaq-pulse-opt in build/dev/bin; put it on PATH."""
    if (_BUILD_BIN / "cudaq-pulse-opt").exists():
        monkeypatch.setenv("PATH", f"{_BUILD_BIN}{os.pathsep}{os.environ.get('PATH', '')}")
    # Both blocks choose their own quantum system.
    monkeypatch.delenv("CUDAQ_PULSE_QUANTUM_SYSTEM", raising=False)


def _first_python_fence(text: str) -> str:
    """The first block fenced with three backticks and ``python``."""
    match = _PYTHON_FENCE.search(text)
    assert match is not None, "no ```python block found"
    return match.group(1)


@pytest.mark.skipif(
    not (_README.is_file() and _GETTING_STARTED.is_file()),
    reason="needs the source tree's README.md and docs/",
)
def test_the_readme_quick_example_runs(capsys):
    readme = _README.read_text()
    code = _first_python_fence(readme)
    namespace: dict = {"__name__": "readme_quick_example"}
    exec(compile(code, "README.md, quick example", "exec"), namespace)
    lines = capsys.readouterr().out.splitlines()
    # The schedule comes first: the lines Getting Started shows for the same
    # kernel, which are also the lines of the README's own output block.
    outputs = [output for _, _, output in code_blocks(_GETTING_STARTED) if output is not None]
    shown = outputs[0]
    assert len(shown) == 3 and shown[0].startswith("length:")
    assert lines[:-1] == shown, "the schedule is not the one Getting Started shows"
    fence = _TEXT_FENCE.search(readme, readme.index(code) + len(code))
    assert fence is not None, "no ```text block after the quick example"
    assert fence.group(1).splitlines() == shown, "the README shows another schedule"
    # Then the one simulated shot. It is not seeded, so its line is any
    # outcome the simulated transmon can give: one of its three levels, the
    # third one included (a few shots in a thousand end in it).
    kernel = namespace["rabi"]
    assert "rabi(qubit, 0.16)" in code and "rabi.lower(qubit, 0.16)" in code
    result = pulse.simulate(kernel, namespace["qubit"], 0.16)
    probability = {branch.levels[0]: branch.probability for branch in result.branches}
    assert set(probability) == {0, 1, 2}
    assert all(p > 0 for p in probability.values())
    assert lines[-1] in {str(level) for level in probability}, (
        f"last line {lines[-1]!r} is not a readout outcome"
    )
    # The README says most shots read 1 and states no number.
    assert "most shots read 1" in " ".join(readme.split())
    assert probability[1] > 0.9


@pytest.mark.skipif(not _GETTING_STARTED.is_file(), reason="needs the source tree's docs/")
def test_the_hello_world_blocks_run_and_print_what_the_pages_show():
    # Getting Started compiles the kernel and prints its schedule; the
    # simulation page defines the same kernel again and simulates it. They
    # run in one namespace, one page after the other, and each output block
    # is what the block before it prints: the schedule and a sweep on
    # Getting Started; on the simulation page the three of its section on
    # gate errors, the one of a simulated kernel and the three of sweeps.
    namespace: dict = {"__name__": "getting_started_hello_world"}
    checked = 0
    for page in (_GETTING_STARTED, _SIMULATION):
        blocks = code_blocks(page)
        assert blocks, f"{page.name} has no python block"
        for _, code, shown in blocks:
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                exec(compile(code, f"{page.name}, Hello World", "exec"), namespace)
            if shown is not None:
                assert printed.getvalue().rstrip("\n").splitlines() == shown, page.name
                checked += 1
    assert checked == 9, f"{checked} output blocks were checked, expected 9"
