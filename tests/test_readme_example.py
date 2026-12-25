# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The README's example and the getting-started Hello World run.

They run as a reader would run them, in a fresh namespace. The README's
"Get started in 2 minutes" block prints what the README shows after it, and
its drive pulse lasts as long as the drive of the kernel Getting Started
schedules. The Hello World of Getting Started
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


def _python_fence_under(text: str, heading: str) -> str:
    """The first block fenced with three backticks and ``python`` under the
    section *heading*."""
    match = _PYTHON_FENCE.search(text, text.index(f"\n{heading}\n"))
    assert match is not None, f"no ```python block under {heading!r}"
    return match.group(1)


@pytest.mark.skipif(not _README.is_file(), reason="needs the source tree's README.md")
def test_the_readme_get_started_block_prints_what_it_shows(capsys):
    readme = _README.read_text()
    code = _python_fence_under(readme, "## Get started in 2 minutes")
    namespace: dict = {"__name__": "readme_get_started"}
    exec(compile(code, "README.md, get started", "exec"), namespace)
    fence = _TEXT_FENCE.search(readme, readme.index(code) + len(code))
    assert fence is not None, "no ```text block after the get-started block"
    assert capsys.readouterr().out.splitlines() == fence.group(1).splitlines()
    # It is the drive of the Getting Started kernel: the same pulse, so the
    # same length as the drive in the schedule shown there.
    if _GETTING_STARTED.is_file():
        outputs = [out for _, _, out in code_blocks(_GETTING_STARTED) if out is not None]
        drive = outputs[0][1].split()
        assert drive[0] == "drive", outputs[0]
        cycles = int(drive[-1]) - int(drive[-3])
        scheduled = namespace["rabi"].lower(namespace["qubit"], 0.16)
        assert [(e.kind, e.end - e.start) for e in scheduled.schedule] == [("drive", cycles)]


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
