# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""docs/api/quantum_system_components.rst runs and prints what it shows.

Its code blocks, and the parts of ``examples/31_driven_oscillator_with_loss.py``
it includes, run in order in one namespace, as a reader who pastes them would
run them, and each output block is what the block before it prints, line for
line, as on a tutorial page.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import pytest

from tests.test_tutorials import _abridges, code_blocks

_PAGE = Path(__file__).resolve().parents[1] / "docs" / "api" / "quantum_system_components.rst"

pytestmark = pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/")


def test_the_page_runs_and_prints_what_it_shows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUDAQ_PULSE_QUANTUM_SYSTEM", raising=False)
    namespace: dict = {"__name__": "quantum_system_components_page"}
    blocks = code_blocks(_PAGE)
    assert sum(shown is not None for _, _, shown in blocks) >= 3
    for number, (classes, code, shown) in enumerate(blocks, 1):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code_object = compile(code, f"{_PAGE.name}, block {number}", "exec", dont_inherit=True)
            exec(code_object, namespace)
        printed = [line.rstrip() for line in out.getvalue().splitlines()]
        if shown is None:
            continue
        same = _abridges(shown, printed) if "abridged" in classes else printed == shown
        assert same, f"block {number}: printed {printed!r}, its output block shows {shown!r}"
